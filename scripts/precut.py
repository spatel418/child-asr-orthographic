"""Cut clips that have no processed audio file (source + start/end) to private 16 kHz WAVs, once.

Output: <out>/<clip_id>.wav (mode 600, dir 700). Re-running skips clips already written.
    python -I scripts/precut.py --clips <scratch>/eval/train_all.jsonl --out <scratch>/cuts
"""
import argparse
import collections
import json
import os

import subprocess

import numpy as np
import soundfile as sf

SR = 16000
FFMPEG = os.path.join(os.path.dirname(os.path.realpath(os.sys.executable)), "ffmpeg")


def decode(src):
    """Whole file -> float32 mono 16 kHz, through ffmpeg (handles m4a/mp3/flac/wav)."""
    out = subprocess.run([FFMPEG, "-v", "error", "-nostdin", "-i", src, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, action="append", help="one or more clip lists")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, mode=0o700, exist_ok=True)
    by_src = collections.defaultdict(list)
    for r in (json.loads(l) for f in a.clips for l in open(f, encoding="utf-8")):
        if "path" not in r and not os.path.exists(os.path.join(a.out, r["clip_id"] + ".wav")):
            by_src[r["source_path"]].append(r)
    n = 0
    for src, rows in sorted(by_src.items()):
        y = decode(src)
        for r in rows:
            s = 0 if r["start"] is None else int(r["start"] * SR)
            e = len(y) if r["end"] is None else int(r["end"] * SR)
            if e <= s:
                raise SystemExit(f"empty cut {r['clip_id']}: stop")
            p = os.path.join(a.out, r["clip_id"] + ".wav")
            sf.write(p + ".tmp.wav", y[s:e], SR, subtype="FLOAT")
            os.chmod(p + ".tmp.wav", 0o600)
            os.replace(p + ".tmp.wav", p)
            n += 1
    print(f"cut {n} clips from {len(by_src)} source files")


if __name__ == "__main__":
    main()

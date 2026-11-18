"""Transcribe an eval list with a Qwen3-ASR model through vLLM (qwen_asr). Private JSONL out (mode 600).

Adapted from pasketti-inference/scripts/transcribe_word.py: librosa 16 kHz mono, qwen_asr default decoding,
language="English", max_new_tokens=256. Clips with a cut file load it; others are cut from the source file
(each source decoded once, all its clips sliced from it).

    python -I scripts/transcribe.py --clips <scratch>/eval/val.jsonl --model <snapshot dir> --out <scratch>/hyps/x.jsonl
"""
import argparse
import collections
import json
import os
import time

import librosa
import numpy as np

SR = 16000


CUTS = "/projects/p32576/simron/scratch/orthographic/cuts"


def load_audio(rows):
    """rows -> list of float32 arrays, same order."""
    out = [None] * len(rows)
    by_src = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if "path" in r:
            out[i] = librosa.load(r["path"], sr=SR, mono=True)[0]
        elif os.path.exists(os.path.join(CUTS, r["clip_id"] + ".wav")):   # pre-cut (scripts/precut.py)
            out[i] = librosa.load(os.path.join(CUTS, r["clip_id"] + ".wav"), sr=SR, mono=True)[0]
        else:
            by_src[r["source_path"]].append(i)
    for src, idx in by_src.items():
        y = librosa.load(src, sr=SR, mono=True)[0]
        for i in idx:
            r = rows[i]
            a = 0 if r["start"] is None else int(r["start"] * SR)
            b = len(y) if r["end"] is None else int(r["end"] * SR)
            out[i] = y[a:b]
    for i, y in enumerate(out):
        if y is None or len(y) == 0:
            raise SystemExit(f"empty audio for clip {rows[i]['clip_id']}: stop")
    return [np.ascontiguousarray(y, dtype=np.float32) for y in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--model", required=True, help="local snapshot dir (pinned revision)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--gpu-mem", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not os.path.isdir(a.model):
        raise SystemExit("--model must be a local snapshot dir")

    from qwen_asr import Qwen3ASRModel

    rows = [json.loads(l) for l in open(a.clips, encoding="utf-8")]
    # keep source-cut clips of one file in one chunk: sort by source
    rows.sort(key=lambda r: (r.get("source_path", ""), r.get("start") or 0))
    if a.limit:
        rows = rows[: a.limit]
    done = {}
    if os.path.exists(a.out + ".tmp"):   # resume a crashed run
        for l in open(a.out + ".tmp", encoding="utf-8"):
            try:
                r = json.loads(l)
                done[r["clip_id"]] = l
            except json.JSONDecodeError:
                break
    rows = [r for r in rows if r["clip_id"] not in done]
    print(f"resuming: {len(done)} clips already done", flush=True)
    print(f"model {a.model}; {len(rows)} clips", flush=True)
    asr = Qwen3ASRModel.LLM(a.model, gpu_memory_utilization=a.gpu_mem,
                            max_inference_batch_size=a.batch_size, max_new_tokens=a.max_new_tokens)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fd = os.open(a.out + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    t0 = time.time()
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("".join(done.values()))
        for s in range(0, len(rows), a.chunk_size):
            chunk = rows[s: s + a.chunk_size]
            audio = load_audio(chunk)
            res = asr.transcribe(audio=[(y, SR) for y in audio], language="English")
            if len(res) != len(chunk):
                raise SystemExit("output count mismatch: stop")
            for r, y, o in zip(chunk, audio, res):
                f.write(json.dumps({"clip_id": r["clip_id"], "hyp": o.text, "sec": round(len(y) / SR, 3)},
                                   ensure_ascii=False) + "\n")
            print(f"{s + len(chunk)}/{len(rows)} clips, {time.time() - t0:.0f}s", flush=True)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

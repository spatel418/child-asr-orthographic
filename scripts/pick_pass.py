"""Pick the SFT pass with the lowest pooled val WER (same normalizer and rules as scripts/score.py).

    python -I scripts/pick_pass.py --clips <val.jsonl> --pass pass-1=<hyps.jsonl> --pass pass-2=<hyps.jsonl> ... --out pick.json
Prints the best pass name on the last line. Numbers only.
"""
import argparse
import json
import os
import sys

import jiwer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import NORM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--pass", dest="passes", action="append", required=True, help="name=hyps.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    clips = [json.loads(l) for l in open(a.clips, encoding="utf-8")]
    refs = {r["clip_id"]: NORM(r["ref"]) for r in clips}
    refs = {k: v for k, v in refs.items() if v.strip()}
    wers = {}
    for spec in a.passes:
        name, path = spec.split("=", 1)
        hyp = {r["clip_id"]: r["hyp"] for r in map(json.loads, open(path, encoding="utf-8"))}
        missing = [k for k in refs if k not in hyp]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} val clips missing: stop")
        n = e = 0
        for k, ref in refs.items():
            o = jiwer.process_words(ref, NORM(hyp[k]) or "")
            n += o.hits + o.substitutions + o.deletions
            e += o.substitutions + o.deletions + o.insertions
        wers[name] = e / n
        print(f"{name}: WER {wers[name]:.4f}", flush=True)
    best = min(wers, key=wers.get)
    json.dump({"rule": "lowest pooled val WER", "wers": wers, "best": best, "n_clips": len(refs)},
              open(a.out, "w"), indent=1)
    print(best)


if __name__ == "__main__":
    main()

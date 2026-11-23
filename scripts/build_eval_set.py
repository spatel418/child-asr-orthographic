"""Eval clip list for one split of "orthographic v1" (default: val). Private JSONL (mode 600) outside the repo.

Clip rules (decided 2026-11-18): split by child (splits/orthographic/v1); Providence under 24 months left out;
clips without timing left out; reference = wordset w1 text (what was audible, lowercase a-z and apostrophe);
clips flagged unintelligible / digits / empty / no_signal / too_short / too_long left out. Audio: the plain
(not denoised) cut clip when one exists; otherwise source file + start/end, cut at transcription time (Providence
age-2 and MyST development clips were never cut by the phoneme pipeline). Source cuts skip loudness normalization.

    python -I scripts/build_eval_set.py --data <data root>/child_asr --split val --out <scratch>/eval/val.jsonl
"""
import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wordset import BLOCKING, normalize_chat, normalize_plain  # noqa: E402

SKIP_WORD_FLAGS = BLOCKING | {"no_time", "no_audio", "too_short", "too_long"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "testA", "testB", "testC"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--open-test", action="store_true", help="the one-time final test (research log 2026-11-22 plan)")
    a = ap.parse_args()
    if a.split.startswith("test") and not a.open_test:
        raise SystemExit("test sets are opened once, at the end: refuse without --open-test")

    kids = set(open(os.path.join(a.data, "splits", "orthographic", "v1", f"{a.split}.txt")).read().split())
    path = {}
    for p in sorted(glob.glob(os.path.join(a.data, "processed", "index", "*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            path[r["clip_id"]] = r["plain_path"]

    out, drop = [], collections.Counter()

    def add(r, ref, flags):
        if r["child_id"] not in kids:
            return
        if r["corpus"] == "Providence" and (r["age_months"] or 0) < 24:
            drop["providence_under_24m"] += 1
        elif r["duration"] is None:
            drop["no_timing"] += 1
        elif flags & SKIP_WORD_FLAGS:
            drop["flag:" + sorted(flags & SKIP_WORD_FLAGS)[0]] += 1
        elif r.get("sip_sealed") and a.split != "testC":
            raise SystemExit("sealed child outside testC: stop")
        else:
            src = {"path": path[r["clip_id"]]} if r["clip_id"] in path else \
                {"source_path": r["source_path"], "start": r["start"], "end": r["end"]}
            if "path" not in src:
                drop["kept_cut_from_source"] += 1
            out.append({"clip_id": r["clip_id"], **src, "corpus": r["corpus"],
                        "child": r["child_id"], "age_months": r["age_months"], "group": r["group"],
                        "duration": r["duration"], "ref": ref})

    for f in sorted(glob.glob(os.path.join(a.data, "manifests", "orthographic", "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            add(r, r["words"], set(r["flags"]))
    for f in sorted(glob.glob(os.path.join(a.data, "manifests", "phonetic", "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("orthographic"):
                drop["no_word_text"] += 1
                continue
            ref, flags = (normalize_plain if r["corpus"] == "SPROUT" else normalize_chat)(r["orthographic"])
            add(r, ref, flags | (set(r["flags"]) & {"too_short", "too_long", "no_audio"}))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = collections.Counter()
    for r in out:
        h[r["corpus"]] += r["duration"] / 3600
    print(f"{a.split}: {len(out)} clips, {sum(h.values()):.1f} h, {len({r['child'] for r in out})} children")
    print("hours by corpus:", {k: round(v, 1) for k, v in sorted(h.items())})
    print("dropped:", dict(drop))


if __name__ == "__main__":
    main()

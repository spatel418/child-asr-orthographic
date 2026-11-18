"""Word-model split "orthographic v1", by child.

Rules (decided with the user, 2026-11-18):
1. Every child already in the phonetic v2 split keeps that split (train / val / testA / testB / testC).
   Sealed SPROUT children must be in testC (checked).
2. MyST: official split by student: train -> train, development -> val, test -> testA.
3. Other word-only corpora (OCSC, EllisWeismer, Cameron): by child, within corpus x group, seed 0:
   10% of children to val, 10% to testA, rest train.
4. Clips without timing (duration None) are left out and counted.
Writes <data>/splits/orthographic/v1/{train,val,testA,testB,testC}.txt (child IDs) + SPLITS.json, read-only.
Prints the report (hours and children by split, corpus, age band, group). Numbers only.

    python -I scripts/make_split.py --data <data root>/child_asr [--dry-run]
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import random

SPLITS = ("train", "val", "testA", "testB", "testC")
WORD_ONLY = ("OCSC", "EllisWeismer", "Cameron")
MYST = {"train": "train", "development": "val", "test": "testA"}
HELD = 0.10
SEED = 0


def band(m):
    if m is None:
        return "unknown"
    y = int(m // 12)
    return "<3" if y < 3 else str(y) if y <= 5 else "6-7" if y <= 7 else "8-10" if y <= 10 else "11+"


def load(data):
    rows = []
    for f in sorted(glob.glob(os.path.join(data, "manifests", "orthographic", "*.jsonl"))):
        rows += [dict(json.loads(l), _text=json.loads(l).get("words")) for l in open(f, encoding="utf-8")]
    for f in sorted(glob.glob(os.path.join(data, "manifests", "phonetic", "*.jsonl"))):
        rows += [dict(json.loads(l), _text=json.loads(l).get("orthographic")) for l in open(f, encoding="utf-8")]
    return [r for r in rows if r["_text"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    v2 = {}
    for s in SPLITS:
        for c in open(os.path.join(a.data, "splits", "phonetic", "v2", f"{s}.txt")).read().split():
            v2[c] = s
    rows = load(a.data)
    no_time = collections.Counter(r["corpus"] for r in rows if r["duration"] is None)
    rows = [r for r in rows if r["duration"] is not None]

    # one group per child: most common across its clips
    gc = collections.defaultdict(collections.Counter)
    corpus_of = collections.defaultdict(set)
    myst_part = collections.defaultdict(set)
    for r in rows:
        gc[r["child_id"]][r["group"]] += 1
        corpus_of[r["child_id"]].add(r["corpus"])
        if r["corpus"] == "MyST":
            myst_part[r["child_id"]].add(r["myst_part"])
    group = {c: g.most_common(1)[0][0] for c, g in gc.items()}

    split = {}
    for c in corpus_of:
        if c in v2:
            split[c] = v2[c]
        elif corpus_of[c] == {"MyST"}:
            parts = myst_part[c]
            if len(parts) != 1:
                raise SystemExit(f"MyST child in {len(parts)} official parts: stop")
            split[c] = MYST[parts.pop()]
    rng = random.Random(SEED)
    for corpus in WORD_ONLY:
        by_group = collections.defaultdict(list)
        for c in sorted(corpus_of):
            if c not in split and corpus_of[c] == {corpus}:
                by_group[group[c]].append(c)
        for g in sorted(by_group):
            kids = by_group[g]
            rng.shuffle(kids)
            k = max(1, round(HELD * len(kids)))
            for c in kids[:k]:
                split[c] = "val"
            for c in kids[k:2 * k]:
                split[c] = "testA"
            for c in kids[2 * k:]:
                split[c] = "train"
    missing = [c for c in corpus_of if c not in split]
    if missing:
        raise SystemExit(f"{len(missing)} children with no split rule (e.g. corpora {sorted(corpus_of[missing[0]])}): stop")
    for r in rows:
        if r.get("sip_sealed") and split[r["child_id"]] != "testC":
            raise SystemExit("sealed child outside testC: stop")
    for c, s in v2.items():
        if c in split and split[c] != s:
            raise SystemExit("phonetic v2 assignment changed: stop")

    # ---- report ----
    H = collections.defaultdict(float)
    K = collections.defaultdict(set)
    for r in rows:
        s, c = split[r["child_id"]], r["child_id"]
        for key in [("corpus", r["corpus"]), ("age", band(r["age_months"])), ("group", group[c]), ("all", "all"),
                    ("age x group", f"{band(r['age_months'])} {group[c]}")]:
            H[(key, s)] += r["duration"] / 3600
            K[(key, s)].add(c)
    keys = sorted({k for k, _ in H}, key=lambda k: (["all", "group", "age", "age x group", "corpus"].index(k[0]), k[1]))
    print(f"left out (no timing): {dict(no_time)}")
    print(f"{'':30s}" + "".join(f"{s:>16s}" for s in SPLITS) + f"{'total h':>10s}")
    last = None
    for k in keys:
        if k[0] != last:
            print(f"-- by {k[0]}  (hours / children / % of row hours)")
            last = k[0]
        tot = sum(H[(k, s)] for s in SPLITS)
        cells = "".join(f"{H[(k, s)]:6.1f}/{len(K[(k, s)]):4d}/{100 * H[(k, s)] / tot:3.0f}%" if H[(k, s)] else f"{'-':>16s}" for s in SPLITS)
        print(f"{k[1]:30s}{cells}{tot:10.1f}")

    if a.dry_run:
        print("dry run: nothing written")
        return
    out = os.path.join(a.data, "splits", "orthographic", "v1")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: splits are never overwritten")
    os.makedirs(out)
    meta = {"version": "orthographic-v1", "seed": SEED, "held_frac": HELD, "based_on": "phonetic/v2",
            "myst": MYST, "word_only_corpora": list(WORD_ONLY), "left_out_no_timing": dict(no_time), "sha256": {}}
    for s in SPLITS:
        p = os.path.join(out, f"{s}.txt")
        with open(p, "w") as f:
            f.write("".join(f"{c}\n" for c in sorted(c for c in split if split[c] == s)))
        meta["sha256"][s] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        os.chmod(p, 0o444)
    p = os.path.join(out, "SPLITS.json")
    json.dump(meta, open(p, "w"), indent=1)
    os.chmod(p, 0o444)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

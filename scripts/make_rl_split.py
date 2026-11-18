"""80/20 SFT/RL split of the orthographic v1 train children (by child).

Children in the phoneme RL split (splits/phonetic/v2/sub/rl20) keep that assignment. Other train children:
within corpus x group, sorted by age (then by ID hash), every 5th child to RL starting at a seeded offset.
Hours are taken from the train clip list. Writes splits/orthographic/v1/sub/rl20/{sft,rl}.txt + summary.json
(counts only), read-only.

    python -I scripts/make_rl_split.py --data <data root>/child_asr --clips <scratch>/eval/train_all.jsonl
"""
import argparse
import collections
import hashlib
import json
import os
import random

SHARE_EVERY = 5   # 20%
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--clips", required=True)
    a = ap.parse_args()
    out = os.path.join(a.data, "splits", "orthographic", "v1", "sub", "rl20")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: splits are never overwritten")

    ph = os.path.join(a.data, "splits", "phonetic", "v2", "sub", "rl20")
    prev = {c: "sft" for c in open(os.path.join(ph, "sft.txt")).read().split()}
    prev.update({c: "rl" for c in open(os.path.join(ph, "rl.txt")).read().split()})
    train = set(open(os.path.join(a.data, "splits", "orthographic", "v1", "train.txt")).read().split())

    hours, info = collections.Counter(), {}
    for r in map(json.loads, open(a.clips, encoding="utf-8")):
        hours[r["child"]] += r["duration"] / 3600
        info.setdefault(r["child"], (r["corpus"], r["group"], []))[2].append(r["age_months"])
    if set(hours) - train:
        raise SystemExit("clip list has non-train children: stop")

    side = {c: prev[c] for c in hours if c in prev}
    cells = collections.defaultdict(list)
    for c in hours:
        if c not in side:
            corpus, group, ages = info[c]
            ages = [x for x in ages if x is not None]
            cells[(corpus, group)].append((sorted(ages)[len(ages) // 2] if ages else 1e9,
                                           hashlib.sha256(c.encode()).hexdigest(), c))
    rng = random.Random(SEED)
    for key in sorted(cells):
        kids = sorted(cells[key])
        off = rng.randrange(SHARE_EVERY)
        for i, (_, _, c) in enumerate(kids):
            side[c] = "rl" if i % SHARE_EVERY == off else "sft"

    os.makedirs(out)
    summ = {"rl_share": 1 / SHARE_EVERY, "seed": SEED, "based_on": "orthographic/v1 train + phonetic/v2/sub/rl20",
            "cells": []}
    for s in ("sft", "rl"):
        p = os.path.join(out, f"{s}.txt")
        with open(p, "w") as f:
            f.write("".join(f"{c}\n" for c in sorted(c for c in side if side[c] == s)))
        os.chmod(p, 0o444)
        summ[f"children_{s}"] = sum(1 for c in side if side[c] == s)
        summ[f"hours_{s}"] = round(sum(hours[c] for c in side if side[c] == s), 1)
    byc = collections.defaultdict(lambda: collections.Counter())
    for c, s in side.items():
        k = info[c][0] + " " + info[c][1]
        byc[k][s + "_children"] += 1
        byc[k][s + "_hours"] += hours[c]
    for k in sorted(byc):
        v = byc[k]
        summ["cells"].append({"cell": k, **{x: round(y, 2) for x, y in v.items()}})
    p = os.path.join(out, "summary.json")
    json.dump(summ, open(p, "w"), indent=1)
    os.chmod(p, 0o444)
    print(f"sft: {summ['children_sft']} children {summ['hours_sft']} h | rl: {summ['children_rl']} children {summ['hours_rl']} h")
    for c in summ["cells"]:
        tot = c.get("sft_hours", 0) + c.get("rl_hours", 0)
        print(f"  {c['cell']:28s} rl {c.get('rl_children', 0):4d}/{c.get('rl_children', 0) + c.get('sft_children', 0):4d} children, "
              f"rl hours {c.get('rl_hours', 0):6.1f}/{tot:6.1f} ({100 * c.get('rl_hours', 0) / tot:3.0f}%)")


if __name__ == "__main__":
    main()

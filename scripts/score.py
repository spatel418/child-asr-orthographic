"""Score word outputs on an eval list. Numbers only to stdout.

Normalizer (frozen 2026-11-18): Whisper English normalizer (whisper_normalizer package, as on the pasketti-word
card) on both reference and output. Clips whose normalized reference is empty (e.g. only "mm hmm") are left out
and counted. WER = (S + D + I) / reference words, pooled. Per-child bootstrap (children resampled) of each
system minus the baseline.

    python -I scripts/score.py --clips <list.jsonl> --base qwen3asr=<hyps.jsonl> --sys pasketti=<hyps.jsonl>
"""
import argparse
import collections
import json

import jiwer
import numpy as np
from whisper_normalizer.english import EnglishTextNormalizer

NORM = EnglishTextNormalizer()


def band(m):
    if m is None:
        return "unknown"
    y = int(m // 12)
    return str(y) if y <= 5 else "6-7" if y <= 7 else "8-10" if y <= 10 else "11+"


WILD = {"xxx", "yyy", "www"}   # transcriber codes for words nobody could make out


def wild_counts(ref, hyp):
    """Word edit counts where each wildcard in ref matches ANY run of hyp words (0, 1 or more) at no cost, so
    whatever the model writes where the word was unclear is never counted wrong. Returns (scored ref words, S, D, I);
    wildcards are not counted as reference words."""
    import math
    r, h = ref.split(), hyp.split()
    n, m = len(r), len(h)
    INF = math.inf
    dp = [[(INF, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]   # (cost, S, D, I), cost first for min()
    dp[0][0] = (0, 0, 0, 0)
    for j in range(1, m + 1):
        c = dp[0][j - 1]
        dp[0][j] = (c[0] + 1, c[1], c[2], c[3] + 1)
    for i in range(1, n + 1):
        w = r[i - 1] in WILD
        best_prev = (INF, 0, 0, 0)
        for j in range(0, m + 1):
            if w:   # wildcard: absorb any run of hyp words ending at j for free
                best_prev = min(best_prev, dp[i - 1][j])
                dp[i][j] = best_prev
                continue
            c = dp[i - 1][j]
            cand = [(c[0] + 1, c[1], c[2] + 1, c[3])]                      # delete r[i-1]
            if j:
                c = dp[i][j - 1]
                cand.append((c[0] + 1, c[1], c[2], c[3] + 1))              # insert h[j-1]
                c = dp[i - 1][j - 1]
                sub = r[i - 1] != h[j - 1]
                cand.append((c[0] + sub, c[1] + sub, c[2], c[3]))          # match / substitute
            dp[i][j] = min(cand)
    _, S, D, I = dp[n][m]
    return sum(t not in WILD for t in r), S, D, I


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--base", required=True, help="name=hyps.jsonl")
    ap.add_argument("--sys", action="append", default=[])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--allow-partial", action="store_true", help="score only clips present in all outputs (smoke)")
    ap.add_argument("--wildcard", action="store_true",
                    help="SECONDARY score (v2, 2026-11-21): xxx/yyy/www in the reference match any words at no cost")
    a = ap.parse_args()

    clips = {r["clip_id"]: r for r in map(json.loads, open(a.clips, encoding="utf-8"))}
    specs = [a.base] + a.sys
    names = [s.split("=", 1)[0] for s in specs]
    hyps = {s.split("=", 1)[0]: {r["clip_id"]: r["hyp"] for r in map(json.loads, open(s.split("=", 1)[1], encoding="utf-8"))}
            for s in specs}
    ids = [c for c in clips if all(c in h for h in hyps.values())]
    if len(ids) < len(clips) and not a.allow_partial:
        raise SystemExit(f"outputs cover {len(ids)} of {len(clips)} clips: stop (use --allow-partial for smoke)")

    empty = 0
    # per (system, key, child): [ref words, S, D, I, clips]
    acc = {n: collections.defaultdict(lambda: np.zeros(5)) for n in names}
    for cid in ids:
        r = clips[cid]
        ref = NORM(r["ref"])
        if not ref.strip():
            empty += 1
            continue
        keys = [("all", "all"), ("corpus", r["corpus"]), ("age", band(r["age_months"])), ("group", r["group"])]
        for n in names:
            if a.wildcard:
                nw, S_, D_, I_ = wild_counts(ref, NORM(hyps[n][cid]) or "")
                if nw == 0:
                    continue   # reference was only unclear words: nothing to score
                v = np.array([nw, S_, D_, I_, 1])
            else:
                o = jiwer.process_words(ref, NORM(hyps[n][cid]) or "")
                v = np.array([o.hits + o.substitutions + o.deletions, o.substitutions, o.deletions, o.insertions, 1])
            for k in keys:
                acc[n][(k, r["child"])] += v

    def rate(x):
        return (x[1] + x[2] + x[3]) / x[0]

    print(f"clips scored: {len(ids) - empty} (empty after normalization: {empty}); baseline = {names[0]}"
          + ("; WILDCARD scoring (secondary): xxx/yyy/www match anything" if a.wildcard else ""))
    print(f"{'':24s}" + "".join(f"{n:>34s}" for n in names))
    print(f"{'':24s}" + "".join(f"{'WER   sub   del   ins  ins/clip':>34s}" for _ in names))
    groups = sorted({k for k, _ in acc[names[0]]}, key=lambda k: (["all", "group", "age", "corpus"].index(k[0]), k[1]))
    last = None
    for k in groups:
        if k[0] != last:
            print(f"-- by {k[0]}")
            last = k[0]
        cells = []
        for n in names:
            t = sum(v for (kk, _), v in acc[n].items() if kk == k)
            cells.append(f"{rate(t):6.3f} {t[1] / t[0]:5.3f} {t[2] / t[0]:5.3f} {t[3] / t[0]:5.3f} {t[3] / t[4]:6.2f}  ")
        nk = len({c for (kk, c) in acc[names[0]] if kk == k})
        print(f"{k[1] + f' ({nk} ch)':24s}" + "".join(f"{c:>34s}" for c in cells))

    kids = sorted(c for (kk, c) in acc[names[0]] if kk == ("all", "all"))
    M = {n: np.array([acc[n][(("all", "all"), c)] for c in kids]) for n in names}
    idx = np.random.default_rng(0).integers(0, len(kids), size=(a.n_boot, len(kids)))
    for n in names[1:]:
        d = rate(M[n].sum(0)) - rate(M[names[0]].sum(0))
        bs = [rate(M[n][i].sum(0)) - rate(M[names[0]][i].sum(0)) for i in idx]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{n} - {names[0]}: WER {d:+.4f} [{lo:+.4f}, {hi:+.4f}] ({len(kids)} children)")


if __name__ == "__main__":
    main()

"""CPU test for sft.reweight (per-corpus under/over-sampling)."""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import sft  # noqa: E402


def test_reweight():
    rows = [{"clip_id": f"{c}{k}{i}", "child": f"{c}{k}", "corpus": c} for c in "AB" for k in range(3) for i in range(9)]
    out = sft.reweight(rows, {"A": 1 / 3, "B": 2.5}, 0)
    n = Counter(r["child"] for r in out)
    assert all(n[f"A{k}"] == 3 for k in range(3)), n          # a third of 9, every child kept
    assert all(n[f"B{k}"] == 9 * 2 + 4 for k in range(3)), n  # two copies + round(0.5 * 9) = 4 (Python rounds half to even)
    assert sft.reweight(rows, {}, 0) == sorted(rows, key=lambda r: r["clip_id"])
    assert sft.reweight(rows, {"A": 1 / 3}, 0) == sft.reweight(rows, {"A": 1 / 3}, 0)   # seeded
    print("ok test_reweight")


if __name__ == "__main__":
    test_reweight()

"""CPU tests for the pure GRPO pieces in scripts/grpo.py."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import grpo as G  # noqa: E402


def test_clip_wer():
    ref = G.NORM("the big dog")
    assert G.clip_wer(ref, "The big dog.") == 0.0
    assert abs(G.clip_wer(ref, "the dog") - 1 / 3) < 1e-9
    assert abs(G.clip_wer(ref, "") - 1.0) < 1e-9
    assert abs(G.clip_wer(ref, "the big dog ran home fast") - 1.0) < 1e-9   # 3 insertions / 3 words: not capped
    assert G.clip_wer(ref, "the big dog ran home fast now") > 1.0


def test_group_adv():
    r = np.array([[0.0, -1.0, -0.5, -0.5], [-0.2] * 4, [0.0] * 4])
    adv, keep, solved = G.group_adv(r)
    assert keep.tolist() == [True, False, False]
    assert solved.tolist() == [False, False, True]
    assert abs(adv[0].mean()) < 1e-9 and adv[0, 0] > 0 > adv[0, 1]
    assert (adv[1:] == 0).all()


def test_completion_mask():
    gen = torch.tensor([[5, 6, 9, 0, 0], [5, 9, 9, 9, 9], [5, 6, 7, 8, 4]])
    m = G.completion_mask(gen, [9])
    assert m.tolist() == [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]]


def test_group_loss():
    lp = torch.log(torch.full((2, 3), 0.5))
    m = torch.tensor([[1.0, 1, 0], [1, 1, 1]])
    loss, pg, kl = G.group_loss(lp, lp.clone(), m, torch.tensor([1.0, -1.0]), beta=0.1)
    assert abs(float(kl)) < 1e-7                         # same policy: no KL
    assert abs(float(pg) - (-(1 * 2 - 1 * 3) * np.log(0.5) / 5)) < 1e-6
    lp2 = lp.clone().requires_grad_(True)
    G.group_loss(lp2, lp, m, torch.tensor([1.0, -1.0]), 0.1)[0].backward()
    assert lp2.grad[0, 0] < 0 < lp2.grad[1, 0] and lp2.grad[0, 2] == 0   # raise good, lower bad, mask holds


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)

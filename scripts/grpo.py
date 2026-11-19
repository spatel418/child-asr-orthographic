"""GRPO for Qwen3-ASR-1.7B on word transcripts (single H100, full fine-tune).

Per step: draw N clips; sample G transcripts per clip (temperature 1); reward = minus the clip's WER under the
frozen scorer normalizer (scripts/score.py: Whisper English normalizer on both sides; not capped, so made-up
words cost); advantage = (reward - group mean) / group std; groups where all G score the same are dropped
(no signal) and counted. Loss over kept groups = policy-gradient term (one update per batch, so the PPO ratio
is 1) + beta * per-token KL to the frozen start (k3 estimator), both summed over tokens and divided by the
group's token count. Weights are fp32 (Adam updates at RL learning rates vanish in bf16); math in bf16 autocast.

Val: greedy WER on a fixed val subset (same clips every time, picked by seed) at step 0 and every --val-every
steps; the best is saved model-only as bf16 (vLLM-inferable) in <run-dir>/best. Full val is then run with
scripts/transcribe.py on <run-dir>/best. No resume: a run must fit in one job (--time-limit-min).

    python -I scripts/grpo.py --init <sft pass dir or Qwen3-ASR snapshot> --run-dir <dir> \
        --clips <scratch>/eval/train_all.jsonl --children <rl20/rl.txt> --val-clips <scratch>/eval/val.jsonl
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time

import jiwer
import librosa
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft as S  # noqa: E402  (audio paths, prefix target, forward patch, HF file list)

from whisper_normalizer.english import EnglishTextNormalizer  # noqa: E402

NORM = EnglishTextNormalizer()


# ---------------------------------------------------------------- pure pieces (tests/test_grpo.py)

def clip_wer(ref_norm, hyp):
    """WER of one hypothesis against an already-normalized, non-empty reference. Not capped."""
    h = NORM(hyp)
    o = jiwer.process_words(ref_norm, h or "")
    return (o.substitutions + o.deletions + o.insertions) / (o.hits + o.substitutions + o.deletions)


def group_adv(r, eps=1e-6):
    """r [B, G] rewards -> adv [B, G], keep [B] (group has spread), solved [B] (all perfect)."""
    mean, std = r.mean(1, keepdims=True), r.std(1, keepdims=True)
    keep = std[:, 0] > eps
    adv = np.where(keep[:, None], (r - mean) / (std + 1e-4), 0.0)
    solved = (~keep) & (np.abs(r).max(1) < eps)
    return adv, keep, solved


def completion_mask(gen, eos_ids):
    """gen [N, T] generated ids -> float mask [N, T]: tokens up to and including the first eos."""
    is_eos = torch.zeros_like(gen, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= gen == e
    after = torch.cumsum(is_eos.int(), 1) - is_eos.int()   # eos seen strictly before this position
    return (after == 0).float()


def group_loss(logp, ref_logp, mask, adv, beta):
    """All [G, T] except adv [G]. Returns (loss, pg, kl), each a mean over the group's tokens."""
    n = mask.sum().clamp(min=1)
    pg = -(adv[:, None] * logp * mask).sum() / n
    d = ref_logp - logp
    kl = ((torch.exp(d) - d - 1) * mask).sum() / n
    return pg + beta * kl, pg.detach(), kl.detach()


# ---------------------------------------------------------------- model pieces

def load_rows(path, children=None, max_sec=30.0, limit=0, seed=0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if children:
        keep = set(open(children).read().split())
        rows = [r for r in rows if r["child"] in keep]
    out = []
    for r in rows:
        ref = NORM(r["ref"])
        if not ref.strip() or r["duration"] > max_sec:
            continue
        r["_ref"], r["_audio"] = ref, S.audio_path(r)
        out.append(r)
    out.sort(key=lambda r: r["clip_id"])
    if limit:
        out = random.Random(seed).sample(out, min(limit, len(out)))
    return out


def audio(rows):
    return [librosa.load(r["_audio"], sr=S.SR, mono=True)[0] for r in rows]


def token_logp(model, inputs, seqs, attn, n_prompt, G):
    """Log-prob of each generated token. seqs [G, P+T] (prompt left-padded), attn same shape."""
    out = model(input_ids=seqs, attention_mask=attn,
                input_features=inputs["input_features"].repeat_interleave(G, 0),
                feature_attention_mask=inputs["feature_attention_mask"].repeat_interleave(G, 0), use_cache=False)
    logits = out.logits[:, n_prompt - 1: -1].float()
    return torch.log_softmax(logits, -1).gather(-1, seqs[:, n_prompt:, None])[..., 0]


def save_bf16(model, init_dir, d):
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, state_dict={k: v.to(torch.bfloat16) for k, v in model.state_dict().items()},
                          safe_serialization=True)
    for fn in S.HF_FILES:   # the start's config (bf16 dtype) and processor files
        if os.path.exists(os.path.join(init_dir, fn)):
            shutil.copy2(os.path.join(init_dir, fn), os.path.join(tmp, fn))
    shutil.rmtree(d, ignore_errors=True)
    os.replace(tmp, d)


@torch.no_grad()
def val_wer(model, processor, prompt, rows, max_new, bs=32):
    """Greedy WER on rows, pooled; also SSD WER and inserted words per clip."""
    model.eval()
    tot = {"all": np.zeros(4), "SSD": np.zeros(4)}   # ref words, errors, insertions, clips
    order = sorted(rows, key=lambda r: r["duration"])
    for s in range(0, len(order), bs):
        b = order[s: s + bs]
        inp = processor(text=[prompt] * len(b), audio=audio(b), return_tensors="pt", padding=True,
                        padding_side="left").to(model.device)
        inp["input_features"] = inp["input_features"].to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        g = getattr(g, "sequences", g)
        hyps = processor.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, h in zip(b, hyps):
            o = jiwer.process_words(r["_ref"], NORM(h) or "")
            v = np.array([o.hits + o.substitutions + o.deletions, o.substitutions + o.deletions + o.insertions,
                          o.insertions, 1])
            tot["all"] += v
            if r["group"] == "SSD":
                tot["SSD"] += v
    model.train()
    f = lambda t: (t[1] / t[0] if t[0] else float("nan"), t[2] / t[3] if t[3] else float("nan"))
    (w, ins), (ws, _) = f(tot["all"]), f(tot["SSD"])
    return {"val_wer": w, "val_ins_per_clip": ins, "val_wer_ssd": ws}


def main():
    ap = argparse.ArgumentParser()
    a = ap.add_argument
    a("--init", required=True, help="start model dir (an SFT pass-k dir or the Qwen3-ASR snapshot); also the KL anchor")
    a("--run-dir", required=True)
    a("--clips", required=True)
    a("--children", default=None, help="RL children (rl20/rl.txt)")
    a("--val-clips", required=True)
    a("--val-n", type=int, default=3000, help="fixed val subset for picking the checkpoint")
    a("--group", type=int, default=8)
    a("--clips-per-step", type=int, default=8)
    a("--gen-chunk", type=int, default=0, help="sample this many clips at a time (memory); 0: whole step at once")
    a("--temperature", type=float, default=1.0)
    a("--beta", type=float, default=0.03)
    a("--wer-cap", type=float, default=0.0, help="reward = -min(WER, cap); 0: not capped")
    a("--ce-coef", type=float, default=0.0, help="add this x CE on the reference transcript (SFT loss); 0: off")
    a("--lr", type=float, default=1e-6)
    a("--warmup-steps", type=int, default=20)
    a("--grad-clip", type=float, default=1.0)
    a("--max-new-tokens", type=int, default=128)
    a("--max-sec", type=float, default=30.0)
    a("--epochs", type=int, default=1, help="passes over the RL clips")
    a("--max-steps", type=int, default=0, help="0: until --epochs done")
    a("--val-every", type=int, default=250)
    a("--patience", type=int, default=6, help="stop after this many val checks without a new best")
    a("--time-limit-min", type=float, default=2820)
    a("--limit", type=int, default=0, help="smoke: only N RL clips")
    a("--check-logp", action="store_true", help="smoke: compare forward log-probs with the sampler's")
    a("--seed", type=int, default=0)
    args = ap.parse_args()
    t_end = time.time() + 60 * args.time_limit_min
    os.makedirs(args.run_dir, exist_ok=True)
    if os.path.exists(os.path.join(args.run_dir, "metrics.jsonl")):
        raise SystemExit("run dir already has metrics.jsonl: no resume, use a new run dir")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = load_rows(args.clips, args.children, args.max_sec, args.limit, args.seed)
    vrows = load_rows(args.val_clips, None, args.max_sec)
    vrows = random.Random(args.seed).sample(vrows, min(args.val_n, len(vrows)))
    cfg = {**vars(args), "n_clips": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 2),
           "n_children": len({r["child"] for r in rows}), "n_val": len(vrows),
           "clips_sha256": hashlib.sha256("".join(r["clip_id"] for r in rows).encode()).hexdigest(),
           "val_sha256": hashlib.sha256("".join(sorted(r["clip_id"] for r in vrows)).encode()).hexdigest(),
           "torch": torch.__version__}
    json.dump(cfg, open(os.path.join(args.run_dir, "config.json"), "w"), indent=1)
    print(f"RL: {len(rows)} clips, {cfg['hours']} h, {cfg['n_children']} children; val subset {len(vrows)}", flush=True)

    from qwen_asr import Qwen3ASRModel
    pol = Qwen3ASRModel.from_pretrained(args.init, dtype=torch.float32, device_map=None)
    model, processor = pol.model.cuda(), pol.processor
    S.patch_outer_forward(model)
    model.generation_config.temperature = None   # the shipped 1e-6 fails HF's save check; the shipped file is copied in
    model.generation_config.pad_token_id = 151643
    ref = Qwen3ASRModel.from_pretrained(args.init, dtype=torch.bfloat16, device_map=None).model.cuda().eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": None}]}]
    prompt = processor.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0] + S.PREFIX_TARGET
    tok = processor.tokenizer
    eos_ids = sorted({i for i in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                                  tok.convert_tokens_to_ids("<|endoftext|>")] if isinstance(i, int) and i >= 0})
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]
    collate = S.Collator(processor, prompt[: -len(S.PREFIX_TARGET)])   # SFT's batch builder (target = prefix + ref)
    assert prompt.endswith(S.PREFIX_TARGET)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(rows) / args.clips_per_step)
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup_steps)))
    mf = open(os.path.join(args.run_dir, "metrics.jsonl"), "a")

    def log(d):
        mf.write(json.dumps(d) + "\n")
        mf.flush()
        print(json.dumps(d), flush=True)

    v = val_wer(model, processor, prompt, vrows, args.max_new_tokens)
    best, bad = v["val_wer"], 0
    log({"step": 0, **v})
    save_bf16(model, args.init, os.path.join(args.run_dir, "best"))

    model.train()
    step = 0
    stop = None
    for ep in range(args.epochs):
        order = rows[:]
        random.Random(args.seed + ep).shuffle(order)
        for s in range(0, len(order), args.clips_per_step):
            if step >= total:
                stop = "steps"
                break
            if time.time() > t_end:
                stop = "time"
                break
            b = order[s: s + args.clips_per_step]
            t0 = time.time()
            # Sample in chunks of --gen-chunk clips (memory); each chunk keeps its own left-padded prompt length P.
            ch = args.gen_chunk or len(b)
            rolls, rs = [], []
            for c in range(0, len(b), ch):
                cb = b[c: c + ch]
                inp = processor(text=[prompt] * len(cb), audio=audio(cb), return_tensors="pt", padding=True,
                                padding_side="left").to("cuda")
                inp["input_features"] = inp["input_features"].to(torch.bfloat16)
                P = inp["input_ids"].shape[1]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    g = model.generate(**inp, do_sample=True, temperature=args.temperature, top_k=0, top_p=1.0,
                                       num_return_sequences=args.group, max_new_tokens=args.max_new_tokens,
                                       output_scores=args.check_logp)   # the wrapper always returns a dict
                seqs = g.sequences                                      # [b*G, P+T]
                gen = seqs[:, P:]
                m = completion_mask(gen, eos_ids)
                seqs = torch.where(torch.cat([torch.ones_like(seqs[:, :P]), m.long()], 1).bool(), seqs,
                                   torch.full_like(seqs, pad_id))
                attn = torch.cat([inp["attention_mask"].repeat_interleave(args.group, 0), m.long()], 1)
                hyps = processor.batch_decode(gen * m.long() + pad_id * (1 - m.long()), skip_special_tokens=True)
                rs.append(np.array([clip_wer(row["_ref"], h) for row, h in
                                    zip([x for x in cb for _ in range(args.group)], hyps)]).reshape(len(cb), args.group))
                rolls.append(dict(inp={k: inp[k] for k in ("input_features", "feature_attention_mask")},
                                  seqs=seqs, attn=attn, m=m, gen=gen, P=P, n=len(cb),
                                  scores=g.scores if (args.check_logp and c == 0) else None))
                del g
            w = np.concatenate(rs, 0)                                   # sampled WERs [B, G]
            r = -(np.minimum(w, args.wer_cap) if args.wer_cap > 0 else w)
            adv, keep, solved = group_adv(r)
            t_gen = time.time() - t0

            opt.zero_grad(set_to_none=True)
            kept = np.flatnonzero(keep)
            pgs, kls, chk = [], [], None
            base = 0
            for ro in rolls:
                for j in range(ro["n"]):
                    i = base + j
                    if not keep[i]:
                        continue
                    sl = slice(j * args.group, (j + 1) * args.group)
                    one = {k: v[j: j + 1] for k, v in ro["inp"].items()}
                    seqs, attn, m, gen, P = ro["seqs"], ro["attn"], ro["m"], ro["gen"], ro["P"]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lp = token_logp(model, one, seqs[sl], attn[sl], P, args.group)
                        with torch.no_grad():
                            rlp = token_logp(ref, one, seqs[sl], attn[sl], P, args.group)
                    if ro["scores"] is not None and chk is None:
                        sc = torch.stack(ro["scores"], 1)[sl].float()   # [G, T, V], sampler's logits (temp 1)
                        slp = torch.log_softmax(sc, -1).gather(-1, gen[sl, :, None])[..., 0]
                        dd = (lp.detach() - slp).abs() * m[sl]
                        chk = {"logp_absdiff": float(dd.sum() / m[sl].sum()), "logp_maxdiff": float(dd.max()),
                               "logp_mean_sampler": float((slp * m[sl]).sum() / m[sl].sum()),
                               "logp_mean_forward": float((lp.detach() * m[sl]).sum() / m[sl].sum()),
                               "same_tensor": bool(torch.equal(lp.detach(), slp))}
                    loss, pg, kl = group_loss(lp, rlp, m[sl],
                                              torch.tensor(adv[i], device="cuda", dtype=torch.float32), args.beta)
                    (loss / len(kept)).backward()
                    pgs.append(float(pg))
                    kls.append(float(kl))
                base += ro["n"]
            ce = None
            if args.ce_coef > 0:   # CE on the human transcript (as in SFT), mean over this step's clips
                ces = []
                for c in range(0, len(b), ch):
                    cb = b[c: c + ch]
                    bt = collate([{"audio": x["_audio"], "target": S.PREFIX_TARGET + x["ref"]} for x in cb]).to("cuda")
                    bt["input_features"] = bt["input_features"].to(torch.bfloat16)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(**bt, use_cache=False)
                    (args.ce_coef * out.loss * len(cb) / len(b)).backward()
                    ces.append(float(out.loss) * len(cb))
                    del out, bt
                ce = sum(ces) / len(b)
            m = torch.cat([F.pad(ro["m"], (0, max(x["m"].shape[1] for x in rolls) - ro["m"].shape[1]))
                           for ro in rolls], 0)   # for the tokens stat only
            del rolls, rs
            upd = len(kept) or ce is not None
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)) if upd else 0.0
            if upd:
                opt.step()
            sched.step()
            step += 1
            d = {"step": step, "epoch": ep, "reward": float(r.mean()), "wer_sampled": float(w.mean()),
                 "kept": float(keep.mean()), "n_kept": int(len(kept)), "solved": float(solved.mean()), "pg": float(np.mean(pgs)) if pgs else 0.0,
                 "kl": float(np.mean(kls)) if kls else 0.0, "grad_norm": gn, "tokens": float(m.sum(1).mean()),
                 "sec_gen": round(t_gen, 2), "sec": round(time.time() - t0, 2), "lr": sched.get_last_lr()[0]}
            if ce is not None:
                d["ce"] = ce
            if chk is not None:
                d.update(chk)
            if step % 10 == 0 or step <= 5 or args.check_logp:
                log(d)
            if step % args.val_every == 0:
                v = val_wer(model, processor, prompt, vrows, args.max_new_tokens)
                if v["val_wer"] < best:
                    best, bad = v["val_wer"], 0
                    save_bf16(model, args.init, os.path.join(args.run_dir, "best"))
                else:
                    bad += 1
                log({"step": step, **v, "best": best, "bad": bad})
                if bad >= args.patience:
                    stop = "patience"
                    break
        if stop:
            break
    if step % args.val_every != 0 and stop != "patience":   # final check
        v = val_wer(model, processor, prompt, vrows, args.max_new_tokens)
        if v["val_wer"] < best:
            best = v["val_wer"]
            save_bf16(model, args.init, os.path.join(args.run_dir, "best"))
        log({"step": step, **v, "best": best, "final": True})
    open(os.path.join(args.run_dir, "DONE"), "w").write(f"step {step} stop {stop or 'epochs'} best {best:.4f}\n")
    print(f"done at step {step} ({stop or 'epochs'}); best val-subset WER {best:.4f}", flush=True)


if __name__ == "__main__":
    main()

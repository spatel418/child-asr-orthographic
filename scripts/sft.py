"""SFT of Qwen3-ASR-1.7B on our word train clips (single GPU, chained resumable jobs).

Based on Qwen's official Qwen3-ASR fine-tuning example (Apache-2.0, Alibaba Qwen team), as used by the DrivenData
word-track 3rd place (pasketti-word's recipe): full fine-tune in bf16, target = "language English<asr_text>" + text,
loss on the target tokens only, AdamW, linear decay, 2% warmup, lr 2e-5. Our changes: our clip lists and child
subsets, one GPU, a save at the end of every pass (model only, inferable by vLLM) for picking the pass on val,
and a time limit that saves a resumable checkpoint so the Slurm chain can continue.

    python -I scripts/sft.py --run-dir RUNS/x --clips <scratch>/eval/train_all.jsonl [--children <sft.txt>] \
        --model <Qwen3-ASR snapshot> --epochs 5
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import librosa
import numpy as np
import torch
from transformers import GenerationConfig, Trainer, TrainerCallback, TrainingArguments

SR = 16000
CUTS = "/projects/p32576/simron/scratch/orthographic/cuts"
PREFIX_TARGET = "language English<asr_text>"
HF_FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
            "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "chat_template.json",
            "merges.txt", "vocab.json"]


def patch_outer_forward(model):
    cls = model.__class__
    if getattr(cls, "_forward_patched", False):
        return
    if not hasattr(model, "thinker"):
        raise RuntimeError("model has no .thinker: incompatible qwen_asr version")

    def forward(self, input_ids=None, attention_mask=None, input_features=None, feature_attention_mask=None,
                labels=None, **kw):
        return self.thinker.forward(input_ids=input_ids, attention_mask=attention_mask, input_features=input_features,
                                    feature_attention_mask=feature_attention_mask, labels=labels, **kw)
    cls.forward = forward
    cls._forward_patched = True


def audio_path(r):
    if "path" in r:
        return r["path"]
    p = os.path.join(CUTS, r["clip_id"] + ".wav")
    if not os.path.exists(p):
        raise SystemExit(f"clip {r['clip_id']} has no audio file: run scripts/precut.py first")
    return p


class Clips(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"audio": r["_audio"], "target": PREFIX_TARGET + r["ref"]}


@dataclass
class Collator:
    processor: Any
    prefix_text: str

    def __call__(self, feats: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audios = [librosa.load(f["audio"], sr=SR, mono=True)[0] for f in feats]
        eos = self.processor.tokenizer.eos_token or ""
        # The processor pads on the LEFT by default; the prefix mask below needs right padding.
        full = self.processor(text=[self.prefix_text + f["target"] + eos for f in feats], audio=audios,
                              return_tensors="pt", padding=True, padding_side="right", truncation=False)
        pre = self.processor(text=[self.prefix_text] * len(feats), audio=audios, return_tensors="pt",
                             padding=True, padding_side="right", truncation=False)
        labels = full["input_ids"].clone()
        for i, n in enumerate(pre["attention_mask"].sum(dim=1).tolist()):
            if full["attention_mask"][i, 0] == 0:
                raise RuntimeError("batch is left-padded: label mask would be wrong")
            labels[i, :n] = -100
        labels[full["attention_mask"] == 0] = -100
        full["labels"] = labels
        return full


class CastTrainer(Trainer):
    def _prepare_inputs(self, inputs):
        inputs = super()._prepare_inputs(inputs)
        dt = getattr(self.model, "dtype", None)
        for k, v in list(inputs.items()):
            if dt is not None and torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(dtype=dt)
        return inputs


class PassSaver(TrainerCallback):
    """Model-only save at the end of each pass (inferable: HF files copied), and a time limit."""

    def __init__(self, run_dir, model_path, t_end, off=False):
        self.run_dir, self.model_path, self.t_end, self.off = run_dir, model_path, t_end, off

    def on_epoch_end(self, args, state, control, model=None, **kw):
        if self.off:
            return control
        ep = round(state.epoch)
        d = os.path.join(self.run_dir, f"pass-{ep}")
        if not os.path.exists(os.path.join(d, "DONE")):
            model.save_pretrained(d, safe_serialization=True)
            for fn in HF_FILES:
                if os.path.exists(os.path.join(self.model_path, fn)):
                    shutil.copy2(os.path.join(self.model_path, fn), os.path.join(d, fn))
            open(os.path.join(d, "DONE"), "w").write(f"step {state.global_step}\n")
            print(f"saved {d} (step {state.global_step})", flush=True)
        return control

    def on_step_end(self, args, state, control, **kw):
        if self.t_end and time.time() > self.t_end:
            print(f"time limit at step {state.global_step}: saving checkpoint and stopping", flush=True)
            control.should_save = True
            control.should_training_stop = True
        elif state.global_step >= state.max_steps:
            control.should_save = False   # no 12 GB optimizer checkpoint at the end: the pass saves hold the model
        return control

    def on_log(self, args, state, control, logs=None, **kw):
        if logs:
            with open(os.path.join(self.run_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps({"step": state.global_step, **{k: v for k, v in logs.items()
                                                                  if isinstance(v, (int, float))}}) + "\n")


def reweight(rows, w, seed):
    """Per-corpus re-weighting of each child's clips; every child stays. w[corpus] < 1 keeps that share of the
    child's clips (at least 1); w > 1 repeats them (int part = full copies, fraction = an extra random share)."""
    by = {}
    for r in rows:
        by.setdefault(r["child"], []).append(r)
    kept = []
    for ch, rs in sorted(by.items()):
        f = w.get(rs[0]["corpus"], 1.0)
        rng = random.Random(f"{seed}-{ch}")
        whole, part = int(f), f - int(f)
        kept += rs * whole
        if part > 0:
            kept += rng.sample(rs, max(1, round(part * len(rs))))
    return sorted(kept, key=lambda r: r["clip_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--children", default=None, help="only these children (e.g. the 80% SFT list)")
    ap.add_argument("--model", required=True, help="local Qwen3-ASR snapshot dir")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=12, help="3rd place: 4 GPUs x 3 = 12 clips per step")
    ap.add_argument("--grad-acc", type=int, default=1)
    ap.add_argument("--warmup-ratio", type=float, default=0.02)
    ap.add_argument("--save-steps", type=int, default=2000, help="resumable checkpoint (only the latest kept)")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke tests")
    ap.add_argument("--limit", type=int, default=0, help="use only N clips (smoke / overfit)")
    ap.add_argument("--time-limit-min", type=float, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pass-save", action="store_true", help="smoke tests: no per-pass model saves")
    ap.add_argument("--corpus-weight", default=None,
                    help="JSON {corpus: w}: w<1 keeps that share of each child's clips, w>1 repeats them (2 = twice); unlisted = 1")
    a = ap.parse_args()
    t_end = time.time() + 60 * a.time_limit_min if a.time_limit_min else 0
    os.makedirs(a.run_dir, exist_ok=True)

    rows = [json.loads(l) for l in open(a.clips, encoding="utf-8")]
    if a.children:
        keep = set(open(a.children).read().split())
        rows = [r for r in rows if r["child"] in keep]
    rows.sort(key=lambda r: r["clip_id"])
    if a.corpus_weight:
        rows = reweight(rows, json.load(open(a.corpus_weight)), a.seed)
    if a.limit:
        rows = random.Random(a.seed).sample(rows, a.limit)
    for r in rows:
        r["_audio"] = audio_path(r)
    cfg = {**vars(a), "n_clips": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 2),
           "n_children": len({r["child"] for r in rows}),
           "clips_sha256": hashlib.sha256("".join(r["clip_id"] for r in rows).encode()).hexdigest(),
           "children_sha256": hashlib.sha256(open(a.children, "rb").read()).hexdigest() if a.children else None,
           "corpus_weight_map": json.load(open(a.corpus_weight)) if a.corpus_weight else None,
           "torch": torch.__version__}
    cfg_path = os.path.join(a.run_dir, "config.json")
    if os.path.exists(cfg_path):   # resuming: data and recipe must match
        old = json.load(open(cfg_path))
        for k in ("clips_sha256", "epochs", "lr", "batch_size", "grad_acc", "model", "limit"):
            if old.get(k) != cfg.get(k):
                raise SystemExit(f"resume mismatch on {k}: stop")
    else:
        json.dump(cfg, open(cfg_path, "w"), indent=1)
    print(f"{len(rows)} clips, {cfg['hours']} h, {cfg['n_children']} children", flush=True)

    from qwen_asr import Qwen3ASRModel
    torch.manual_seed(a.seed)
    w = Qwen3ASRModel.from_pretrained(a.model, dtype=torch.bfloat16, device_map=None)
    model, processor = w.model, w.processor
    patch_outer_forward(model)
    model.generation_config = GenerationConfig.from_model_config(model.config)
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": None}]}]
    prefix_text = processor.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0]

    targs = TrainingArguments(
        output_dir=os.path.join(a.run_dir, "ckpt"), per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_acc, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
        lr_scheduler_type="linear", warmup_ratio=a.warmup_ratio, logging_steps=50, save_strategy="steps",
        save_steps=a.save_steps, save_total_limit=1, save_safetensors=True, bf16=True,
        dataloader_num_workers=a.workers, dataloader_persistent_workers=a.workers > 0, remove_unused_columns=False,
        report_to="none", seed=a.seed, data_seed=a.seed, gradient_checkpointing=False)
    tr = CastTrainer(model=model, args=targs, train_dataset=Clips(rows), data_collator=Collator(processor, prefix_text),
                     callbacks=[PassSaver(a.run_dir, a.model, t_end, a.no_pass_save)])
    ck = os.path.join(a.run_dir, "ckpt")
    last = max((os.path.join(ck, d) for d in os.listdir(ck) if d.startswith("checkpoint-")),
               key=lambda p: int(p.rsplit("-", 1)[1]), default=None) if os.path.isdir(ck) else None
    if last:
        print(f"resuming from {last}", flush=True)
    tr.train(resume_from_checkpoint=last)
    if tr.state.global_step >= tr.state.max_steps:
        open(os.path.join(a.run_dir, "DONE"), "w").write(f"step {tr.state.global_step}\n")
        if os.path.isdir(ck):
            shutil.rmtree(ck)   # resume checkpoint no longer needed (disk is tight)
        print("training finished", flush=True)


if __name__ == "__main__":
    main()

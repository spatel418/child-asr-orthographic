"""CPU check: in a mixed-length batch, the only labelled tokens are exactly target + eos."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import sft  # noqa: E402

M = os.environ["QWEN3_ASR_SNAPSHOT"]


def main():
    from qwen_asr.core.transformers_backend.processing_qwen3_asr import Qwen3ASRProcessor
    proc = Qwen3ASRProcessor.from_pretrained(M)
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": None}]}]
    prefix = proc.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0]
    tmp = os.environ.get("TMPDIR", "/tmp")
    import soundfile as sf
    feats = []
    for k, (sec, txt) in enumerate([(0.7, "hi"), (4.0, "the big dog ran home fast"), (2.0, "a cat")]):
        p = os.path.join(tmp, f"coll_{k}.wav")
        sf.write(p, (0.01 * np.random.randn(int(sec * sft.SR))).astype(np.float32), sft.SR)
        feats.append({"audio": p, "target": sft.PREFIX_TARGET + txt})
    b = sft.Collator(proc, prefix)(feats)
    eos = proc.tokenizer.eos_token
    for i, f in enumerate(feats):
        got = proc.tokenizer.decode(b["labels"][i][b["labels"][i] != -100])
        assert got == f["target"] + eos, (got, f["target"])
    print("ok: labels are exactly target + eos for every row")


if __name__ == "__main__":
    main()

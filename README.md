# child-asr-orthographic

Word-level (orthographic) speech recognition for children's speech: audio in, the words the child said out.

Sister project of [child-asr-phonemes](https://github.com/spatel418/child-asr-phonemes), which outputs IPA of how the child said them. The phoneme model shows *how* a child pronounced something. This model shows *what* they said.

## Status

Planning. No training code yet.

## Plan (draft)

- Start from a pretrained ASR model and fine-tune on child speech. In the DrivenData "On Top of Pasketti" word track, all five prize-winning teams fine-tuned Qwen3-ASR-1.7B.
- Data: child speech with word transcripts from public and licensed corpora (TalkBank, LDC). Splits are by child, never by clip.
- Baseline: the released pasketti-word model, scored on the same validation set.
- Training order: SFT, then RL with a WER-based reward (GRPO).
- One fixed text normalizer, decided before any results, so WER gains can't come from normalization tricks.

## Data rules

- Children's audio and transcripts never leave the compute cluster. No uploads to model hubs or cloud services.
- Experiment tracking gets numbers and hashed IDs only.
- No data, manifests with child IDs, or credentials in this repo.
- Test sets are opened once, at the end. Checkpoints are picked on validation only.
- DrivenData competition data is not used. Their released model is a benchmark only.

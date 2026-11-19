#!/bin/bash
# After an SFT run: transcribe val with every pass, pick the lowest-WER pass, then submit word GRPO from it.
# If the SFT chain is still going (no DONE), re-queue this job behind the chain's current job.
#   sbatch --dependency=afterany:<sft job> --job-name=wafter-<name> slurm/after_sft.sbatch <name> <sft run dir> <rl run dir> <sft job name>
#SBATCH --job-name=wafter
#SBATCH --account=p32992
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd /projects/p32576/simron/repos/child-asr-orthographic
NAME=$1; SFT_DIR=$2; RL_DIR=$3; SFT_JOB=$4
echo "job $SLURM_JOB_ID host $(hostname) commit $(cat .git/$(cut -d" " -f2 .git/HEAD) | cut -c1-7) name $NAME"
if [ ! -f "$SFT_DIR/DONE" ]; then
  NEXT=$(squeue -h -n "$SFT_JOB" -o "%i" | sort -n | tail -1)
  if [ -n "$NEXT" ]; then
    sbatch --account="$SLURM_JOB_ACCOUNT" --dependency=afterany:$NEXT --job-name="$SLURM_JOB_NAME" slurm/after_sft.sbatch "$@"
    echo "SFT not done; re-queued behind job $NEXT"; exit 0
  fi
  echo "SFT chain stopped without DONE: stop"; exit 1
fi
export HF_HOME=/projects/p32576/simron/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=/projects/p32576/simron/scratch/xdg_cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/torchinductor TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
unset TRANSFORMERS_CACHE
PY=/projects/p32576/simron/envs/pasketti-word/bin/python
E=/projects/p32576/simron/scratch/orthographic/eval
H=/projects/p32576/simron/scratch/orthographic/hyps
PASSES=(); SYS=()
for d in $(ls -d "$SFT_DIR"/pass-* | sort -t- -k2 -n); do
  [ -f "$d/DONE" ] || continue
  p=$(basename "$d"); out=$H/val_sft-${NAME}_${p}.jsonl
  [ -f "$out" ] || $PY -I scripts/transcribe.py --clips $E/val.jsonl --model "$d" --out "$out"
  PASSES+=(--pass "$p=$out"); SYS+=(--sys "$p=$out")
done
[ ${#PASSES[@]} -gt 0 ] || { echo "no finished passes: stop"; exit 1; }
$PY -I scripts/score.py --clips $E/val.jsonl --base qwen3asr=$H/val_qwen3asr.jsonl "${SYS[@]}"
BEST=$($PY -I scripts/pick_pass.py --clips $E/val.jsonl "${PASSES[@]}" --out "$SFT_DIR/pick.json" | tail -1)
echo "best pass: $BEST"
J=$(sbatch --parsable --account="$SLURM_JOB_ACCOUNT" --job-name=wgrpo-$NAME slurm/grpo.sbatch "$RL_DIR" \
    --init "$SFT_DIR/$BEST" --clips $E/train_all.jsonl \
    --children /projects/p32992/simron/data/child_asr/splits/orthographic/v1/sub/rl20/rl.txt --val-clips $E/val.jsonl)
echo "submitted RL job $J from $SFT_DIR/$BEST"

#!/bin/bash
# Word SFT on one H100, chained: each job runs until ~45 min before the 48 h limit, saves, and resubmits itself
# with the same run dir until scripts/sft.py writes <run-dir>/DONE. A crash (non-zero exit) stops the chain.
#   sbatch slurm/sft.sbatch RUNS/x --clips ... --model ... [--children ...] --epochs 5
#   TLIM=20 NO_CHAIN=1 sbatch --time=00:40:00 slurm/sft.sbatch RUNS/smoke ... --max-steps 50
#SBATCH --job-name=wsft
#SBATCH --account=p32576
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd /projects/p32576/simron/repos/child-asr-orthographic
RUN_DIR=$1; shift
export HF_HOME=/projects/p32576/simron/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset TRANSFORMERS_CACHE
PY=/projects/p32576/simron/envs/pasketti-word/bin/python
mkdir -p "$RUN_DIR"
echo "job $SLURM_JOB_ID host $(hostname) commit $(cat .git/$(cut -d" " -f2 .git/HEAD) | cut -c1-7) run $RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
set +e
$PY -I scripts/sft.py --run-dir "$RUN_DIR" --time-limit-min "${TLIM:-2835}" "$@"
RC=$?
set -e
if [ "$RC" -eq 0 ] && [ ! -f "$RUN_DIR/DONE" ] && [ -z "${NO_CHAIN:-}" ]; then
  N=$(ls logs/${SLURM_JOB_NAME}_*.out 2>/dev/null | wc -l)
  if [ "$N" -lt 12 ]; then sbatch --account="$SLURM_JOB_ACCOUNT" --job-name="$SLURM_JOB_NAME" slurm/sft.sbatch "$RUN_DIR" "$@"; echo "resubmitted"; fi
fi
exit "$RC"

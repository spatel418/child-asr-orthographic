#!/bin/bash
# Word GRPO on one H100. No chaining: a run must fit in one job (grpo.py stops at --time-limit-min).
#   sbatch --job-name=wgrpo-x slurm/grpo.sbatch <run-dir> --init <model dir> --clips ... --children ... --val-clips ...
#SBATCH --job-name=wgrpo
#SBATCH --account=p32992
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/projects/p32576/simron/envs/pasketti-word/bin/python
echo "job $SLURM_JOB_ID host $(hostname) commit $(cat .git/$(cut -d" " -f2 .git/HEAD) | cut -c1-7) run $RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I scripts/grpo.py --run-dir "$RUN_DIR" "$@"

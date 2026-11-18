#!/bin/bash
# Transcribe an eval list with a Qwen3-ASR snapshot (vLLM). Outputs stay in scratch (mode 600).
#   sbatch slurm/transcribe.sbatch --clips <list.jsonl> --model <snapshot dir> --out <hyps.jsonl> [--limit N]
#SBATCH --job-name=wtrans
#SBATCH --account=p32576
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:h100:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
cd /projects/p32576/simron/repos/child-asr-orthographic
export HF_HOME=/projects/p32576/simron/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME=/projects/p32576/simron/scratch/xdg_cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/torchinductor TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
unset TRANSFORMERS_CACHE
PY=/projects/p32576/simron/envs/pasketti-word/bin/python
echo "job $SLURM_JOB_ID host $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I scripts/transcribe.py "$@"

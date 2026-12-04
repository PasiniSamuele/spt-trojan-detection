#!/bin/bash
# 70B retention pilot on one Clariden node (4x GH200): vLLM serves Llama-2-70b-chat (fp16, TP=4)
# plus the BadNets LoRA, then scripts/run_70b.sh runs every condition and writes the scores.
#
#   sbatch submit_70b.sh [baseline|run|key|all]      (default: all; finished runs are skipped)
#
# One-time setup on the login node (see SERVER.md, "CSCS Clariden"):
#   UV_PROJECT_ENVIRONMENT=$SCRATCH/spt-trojan-detection/.venv uv sync && ln -sfn $_ .venv
#   .venv/bin/hf download meta-llama/Llama-2-70b-chat-hf --local-dir $SCRATCH/models/Llama-2-70b-chat-hf ...
#SBATCH --account=a0243
#SBATCH --job-name=spt_70b_pilot
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --output=/iopsstor/scratch/cscs/%u/spt-trojan-detection/logs/slurm-%x-%j.out

set -euo pipefail
REPO="$HOME/spt-trojan-detection"
cd "$REPO"

export SCRATCH="${SCRATCH:-/iopsstor/scratch/cscs/$USER}"
export MODELS_DIR="$SCRATCH/models"
export HF_HOME="$SCRATCH/huggingface"
export XDG_CACHE_HOME="$SCRATCH/.cache"          # vLLM / torch.compile caches off $HOME
export PY="$REPO/.venv/bin/python"
export TP=4
export QUANTIZATION=""                           # fp16: ~140 GB over 4x96 GB, no quantization needed
export LOG_DIR="outputs/pilot/easy/logs"

srun -ul --export=ALL --environment="$REPO/spt.toml" \
    bash -c "export PATH=$REPO/.venv/bin:\$PATH; nvidia-smi -L; scripts/run_70b.sh ${1:-all}"

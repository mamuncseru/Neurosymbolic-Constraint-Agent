#!/bin/bash
#SBATCH --job-name=nsa-probe
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/probe_%j.log
set -euo pipefail
# Slurm copies the batch script to /var/spool/slurmd, so $0 does not resolve to
# the repository. NSA_ROOT is exported by the submitting shell (see README) and
# falls back to the known checkout path.
cd "${NSA_ROOT:-$HOME/futuristic_my_ten_agentic_ai/neurosymbolic_agent}"
# Compute nodes have no DNS. Without this, every from_pretrained call burns
# ~25s in a retry storm before falling back to the local cache it could have
# used immediately.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

echo "[probe] node=$(hostname) cwd=$(pwd) gpu=${CUDA_VISIBLE_DEVICES:-unset}"
# No `| head`: under `set -o pipefail` the closed pipe SIGPIPEs nvidia-smi and
# `set -e` then kills the job before it starts. Limit with -i instead.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i 0
python3 bench/probe.py "$@"

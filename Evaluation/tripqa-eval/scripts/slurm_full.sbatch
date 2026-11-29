#!/bin/bash
# Only for clusters that use SLURM. Edit the partition, GPU count and time for your server.
#SBATCH --job-name=tripqa-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate                  # or: conda activate tripqa
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}  # model weights cache; put it on a large disk
bash scripts/run_full.sh

#!/bin/bash
# Steps 2-3: train RotatE + retrieve top-K candidates.   sbatch slurm/01_rotate.slurm
#SBATCH -J pa-rotate
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -A YOUR_ALLOCATION
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pathagent

python scripts/02_train_rotate.py
python scripts/03_retrieve_candidates.py
python scripts/05_build_subsets.py

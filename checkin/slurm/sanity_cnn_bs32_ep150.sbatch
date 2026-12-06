#!/bin/bash
#SBATCH -J g10_sanity_cnn32_ep150
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH --requeue
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
# Diagnostic: custom CNN overfit test with more optimizer steps (batch 32 -> 8 steps/epoch, 1200 steps in 150 epochs)
# to separate "too few steps" from a real bug. Exits 1 if it still fails.
source /weka/data/lab/yan/zijian/575/slurm/env.sh
set -euo pipefail
python deep.py --run custom_cnn --overfit 256 --epochs 150 --batch 32 --workers 4 --strict
echo "end=$(date -Is)"

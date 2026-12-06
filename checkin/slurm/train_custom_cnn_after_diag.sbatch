#!/bin/bash
#SBATCH -J g10_custom_cnn
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
# 1) overfit diagnostic for the scratch CNN with enough optimizer steps (batch 32, 150 epochs = 1,200 steps);
#    exits non-zero (and stops the job) if train accuracy stays <= 95%.
# 2) only then the full custom_cnn run (plan settings: 40 epochs, lr 1e-3, wd 1e-4, warmup 2, batch 128).
source /weka/data/lab/yan/zijian/575/slurm/env.sh
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
if [ ! -f $PROJ/results/sanity/custom_cnn_overfit_bs32_ep150.json ]; then
  python deep.py --run custom_cnn --overfit 256 --epochs 150 --batch 32 --workers 4 --strict
fi
python deep.py --run custom_cnn --workers 4
echo "end=$(date -Is)"

#!/bin/bash
#SBATCH -J g10_sanity
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
source /weka/data/lab/yan/zijian/575/slurm/env.sh
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python sanity.py
python deep.py --run resnet50 --overfit 256 --epochs 30 --workers 4
python deep.py --run custom_cnn --overfit 256 --epochs 30 --workers 4
echo "end=$(date -Is)"

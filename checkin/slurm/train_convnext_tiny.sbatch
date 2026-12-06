#!/bin/bash
#SBATCH -J g10_convnext_tiny
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
# Preemptible partition: deep.py resumes from results/ckpt/convnext_tiny_last.pt after a requeue.
source /weka/data/lab/yan/zijian/575/slurm/env.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python deep.py --run convnext_tiny --workers 4
echo "end=$(date -Is)"

#!/bin/bash
#SBATCH -J g10_resplit
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH --requeue
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
# Re-run duplicate check + split with the corrected hash rule, then the split-dependent figures.
source /weka/data/lab/yan/zijian/575/slurm/env.sh
set -euo pipefail
python dedup_split.py --hash-rule require-sky
python eda.py
python features.py --figures-only
echo "end=$(date -Is)"

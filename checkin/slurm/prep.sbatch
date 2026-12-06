#!/bin/bash
#SBATCH -J g10_prep
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
source /weka/data/lab/yan/zijian/575/slurm/env.sh
set -euo pipefail
python data.py
python dedup_split.py
python eda.py
echo "end=$(date -Is)"

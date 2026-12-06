#!/bin/bash
#SBATCH -J g10_evaluate
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
# Step 8 on the VALIDATION split only (evaluate.py refuses --split test without --final).
source /weka/data/lab/yan/zijian/575/slurm/env.sh
set -euo pipefail
python evaluate.py --split val
python figures.py
python eda.py                     # re-render F1-F3 (F3 layout fix)
python features.py --figures-only # re-render F4-F5 (title/axis fixes)
python explain.py || echo "F11 (could) failed - skipped"
echo "end=$(date -Is)"

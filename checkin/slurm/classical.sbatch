#!/bin/bash
#SBATCH -J g10_classical
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
source /weka/data/lab/yan/zijian/575/slurm/env.sh
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python classical.py --split val --n-jobs ${SLURM_CPUS_PER_TASK}
echo "end=$(date -Is)"

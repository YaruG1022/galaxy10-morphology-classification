#!/bin/bash
#SBATCH -J g10_blankscan
#SBATCH -p kamiak
#SBATCH --exclude=sn19
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH --requeue
#SBATCH -o /weka/data/lab/yan/zijian/575/results/logs/slurm_%x_%j.out
source /weka/data/lab/yan/zijian/575/slurm/env.sh
set -euo pipefail
python blank_scan.py

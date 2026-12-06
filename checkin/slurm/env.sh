# sourced by every job script
export PROJ=/weka/data/lab/yan/zijian/575
export PATH=$PROJ/env/bin:$PATH
export HF_HOME=$PROJ/cache/hf TORCH_HOME=$PROJ/cache/torch PIP_CACHE_DIR=$PROJ/cache/pip
export HF_HUB_OFFLINE=1
export MPLCONFIGDIR=$PROJ/cache/mpl
export PYTHONUNBUFFERED=1
cd $PROJ/src
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} restart=${SLURM_RESTART_COUNT:-0} cpus=${SLURM_CPUS_PER_TASK:-?} start=$(date -Is)"

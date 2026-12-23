#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec 9>run.lock
flock -n 9 || exit 1
echo $$ >pid
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
nvidia-smi -i 0,1 --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 2 >>gpu.csv &
monitor=$!
trap 'rc=$?; kill "$monitor" || true; echo "exit $rc" >status' EXIT
if [ ! -f data.pkl ]; then
  echo indexing >status
  python prepare.py
fi
echo training >status
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29896 NCCL_P2P_DISABLE=1
python fit.py

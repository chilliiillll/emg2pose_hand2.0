#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/../e2e896:$PWD/../" PYTHONUNBUFFERED=1
exec 9>"$1.lock"
flock -n 9 || exit 1
exec >>"$1.log" 2>&1
echo $$ >"$1.pid"
trap 'echo $? >"$1.exit"' EXIT
if [ "$1" = cpu ]; then
  export CUDA_VISIBLE_DEVICES=""
  exec 8>cpu.running
  taskset -c 76-79 nice -n 8 python analysis.py
  exit
fi
export CUDA_VISIBLE_DEVICES="$1"
nvidia-smi -i "$1" --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 2 >>"$1.csv" &
mon=$!
trap 'rc=$?; kill "$mon" || true; echo $rc >"$1.exit"' EXIT
if [ ! -f "ready$(($1-2))" ]; then
  taskset -c "$2" python cache.py "$1"
fi
until [ -f ready0 ] && [ -f ready1 ] && [ -f train_ready ]; do sleep 3; done
taskset -c "$2" python screen.py "$1"

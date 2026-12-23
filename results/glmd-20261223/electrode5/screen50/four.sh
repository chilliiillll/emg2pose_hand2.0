#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../e2e896:$PWD/../" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RUN=${1:-smoke}
[[ "$RUN" == full || "$RUN" == smoke ]]
mkdir -p "four/$RUN"
exec 9>"four/$RUN/lock"
flock -n 9
pids=()
for i in 0 1 2 3; do
 CUDA_VISIBLE_DEVICES=$i python -u four.py "$i" >"four/$RUN/$i.log" 2>&1 &
 pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
(( rc == 0 )) || exit 1
python -u four_stats.py

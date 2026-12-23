#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../e2e896:$PWD/../" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export REACH_DIR=formal_reach
mkdir -p formal_reach
exec 9>reach.lock
flock -n 9
echo $$ >formal_reach/pid
pair(){
    echo "$(date) $1"
    CUDA_VISIBLE_DEVICES=0 python -u reach.py "$1" 0 >formal_reach/"$1".0.log 2>&1 &
    a=$!
    CUDA_VISIBLE_DEVICES=1 python -u reach.py "$1" 1 >formal_reach/"$1".1.log 2>&1 &
    b=$!
    rc=0
    wait "$a" || rc=1
    wait "$b" || rc=1
    return "$rc"
}
if [[ ! -e formal_reach/states.pt ]]; then
    DEVICES=0,1 python -u ../../../../gpu_keepalive.py >formal_reach/keep.log 2>&1 &
    k=$!
    trap 'kill "$k" 2>/dev/null || true' EXIT
    pair index
    kill "$k"
    wait "$k" || true
    trap - EXIT
    python reach.py merge 0
fi
for model in 896 C1 C3 C0; do
    pair "$model"
done
echo "$(date) complete"

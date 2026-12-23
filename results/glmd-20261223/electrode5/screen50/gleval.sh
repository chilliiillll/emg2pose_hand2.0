#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../e2e896:$PWD/.." OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
dir=glmd/evaluation
mkdir -p "$dir"
exec 8>glmd/eval.lock
flock -n 8
echo $$ >glmd/eval.pid
echo "$(date) waiting for training"
exec 9>glmd/lock
flock 9
trap 'echo "$(date) exit=$? stage=${stage:-lock}"' EXIT
python -u gleval.py lock
for stage in tracking merge_tracking full motion u14 prepare sensitivity closed G1 latency strength swap reach reach_summary hold G23 bootstrap; do
    if [[ -f "$dir/$stage.done" ]]; then continue; fi
    echo "$(date) $stage"
    case "$stage" in
        tracking|full|swap|reach)
            CUDA_VISIBLE_DEVICES=0 SHARD=0 python -u gleval.py "$stage" >"$dir/$stage.0.log" 2>&1 &
            a=$!
            CUDA_VISIBLE_DEVICES=1 SHARD=1 python -u gleval.py "$stage" >"$dir/$stage.1.log" 2>&1 &
            b=$!
            rc=0
            wait "$a" || rc=1
            wait "$b" || rc=1
            [[ $rc == 0 ]]
            ;;
        bootstrap) python -u glstats.py ;;
        *) python -u gleval.py "$stage" ;;
    esac
    touch "$dir/$stage.done"
done
echo "$(date) evaluation complete"
if [[ $$ == 14607 && -f glmd/shutdown-14607.once ]]; then
    [[ -s "$dir/bootstrap.csv" && -s "$dir/focus.csv" && -f "$dir/bootstrap.done" ]]
    mv glmd/shutdown-14607.once glmd/shutdown-14607.requested
    echo "$(date) requesting AutoDL shutdown after successful evaluation"
    sync
    /usr/bin/shutdown
fi

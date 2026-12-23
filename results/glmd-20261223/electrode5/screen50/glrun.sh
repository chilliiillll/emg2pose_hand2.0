#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../e2e896:$PWD/.." OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p glmd
exec 9>glmd/lock
flock -n 9
echo $$ >glmd/pid
if [[ ! -e glmd/train0.count || ! -e glmd/train1.count ]]; then
 DEVICES=0,1 DUTY=.15 python -u ../../../../gpu_keepalive.py >glmd/keep.log 2>&1 &
 k=$!
 trap 'kill "$k" 2>/dev/null || true' EXIT
 python -u glcache.py 0 >glmd/cache0.log 2>&1 &
 a=$!
 python -u glcache.py 1 >glmd/cache1.log 2>&1 &
 b=$!
 while [[ ! -e glmd/index0 || ! -e glmd/index1 ]]; do
    kill -0 "$a" && kill -0 "$b" || break
    sleep 1
 done
 kill "$k" || true
 wait "$k" || true
 trap - EXIT
 rc=0
 wait "$a" || rc=1
 wait "$b" || rc=1
 [[ $rc == 0 ]]
fi
python -u gltrain.py bench
for mode in bench fit; do
    export GL_INIT="file://$PWD/glmd/rdzv-$$-$mode"
    WORLD_SIZE=2 LOCAL_RANK=0 python -u gltrain.py "$mode" &
    a=$!
    WORLD_SIZE=2 LOCAL_RANK=1 python -u gltrain.py "$mode" &
    b=$!
    rc=0
    wait "$a" || rc=1
    wait "$b" || rc=1
    [[ $rc == 0 ]]
done
echo complete
exec 9>&-
exec bash gleval.sh >>glmd/eval.log 2>&1

#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source scripts/autodl_paths.sh
case "$1" in
gru) run=run5; export CUDA_VISIBLE_DEVICES=0;;
gpm) run=run_gpm5; export CUDA_VISIBLE_DEVICES=1;;
*) exit 2;;
esac
export OMP_NUM_THREADS=1
mkdir -p "$OUT/$1"
exec >>"$OUT/$1.log" 2>&1
rc=0
for stage in val full tracking; do
 echo "$(date) $stage"
 "$PYTHON" -u scripts/paired_eval.py --kind "$1" --long-only --long "$WORK/$run/checkpoints/best.ckpt" --data "$DATA" --stages "$stage" --output "$OUT/$1/$stage" --batch 64 --chunk 3456 || rc=1
done
echo "$(date) exit $rc"
exit "$rc"

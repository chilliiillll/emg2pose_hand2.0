#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${WORK:?directory with run5 and run_gpm5}" "${SHORT:?directory with gru and gpm}" "${OUT:?new absolute output path}"
py=${PYTHON:-python}
mode=${1:-core}
args=()
case "$mode" in
  core|all) args+=(--data "${DATA:?HDF5 root}" --stages val tracking full);;
  controls) args+=(--stages);;
  *) echo 'Usage: run_paired_4090.sh [core|controls|all]' >&2; exit 2;;
esac
if [[ $mode != core ]]; then
  args+=(interventions ridge --cache "${CACHE:?P0 cache root}" --ridge "${RIDGE:?P0.4b gate.pt}")
fi
[[ $OUT == /* && ! -e $OUT ]] || { echo "OUT must be new and absolute" >&2; exit 2; }
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
function evaluate_pair {
  local kind=$1 run=$2 gpu=$3
  CUDA_VISIBLE_DEVICES="$gpu" "$py" scripts/paired_eval.py --kind "$kind" \
    --short "$SHORT/$kind/checkpoints/best.ckpt" --long "$WORK/$run/checkpoints/best.ckpt" \
    --output "$OUT/$kind" --device cuda:0 "${args[@]}" > "$OUT/$kind.log" 2>&1
}
[[ ${GRU_GPU:-0} != ${GPM_GPU:-1} ]] || { echo 'Choose two distinct GPUs' >&2; exit 2; }
evaluate_pair gru run5 "${GRU_GPU:-0}" & gru_pid=$!
evaluate_pair gpm run_gpm5 "${GPM_GPU:-1}" & gpm_pid=$!
status=0
wait "$gru_pid" || status=1
wait "$gpm_pid" || status=1
if ((status)); then echo "Evaluation failed. See $OUT/{gru,gpm}.log" >&2; exit 1; fi
"$py" scripts/compare_paired.py "$OUT"
echo "$OUT/comparison.csv"

#!/usr/bin/env bash
# Resumable experiment queue.
#
# Two lanes, meant to be launched together and left alone:
#   LANE=analysis  CPU-side probes (P0.7 / P0.2 / P0.3)   -- no GPU needed
#   LANE=train     matched-config B and B+C arms           -- the long pole
#
# Every stage writes a marker under $OUT/.done, so re-running the script after
# a crash or a reboot skips whatever already finished. A failing stage records
# $OUT/.done/<stage>.failed and the queue moves on instead of dying.
#
#   nohup env DATA=... META=... LANE=all bash scripts/run_queue.sh &
#
# Required: DATA, META. Optional: CKPT_B, CKPT_BC, OUT, PYTHON, LR, EPOCHS,
# BATCH_SIZE, ACCUM, DEVICES, SEED, ANALYSIS_SPLIT, DEVICE_ANALYSIS.
set -uo pipefail
cd "$(dirname "$0")/.."

: "${DATA:?Set DATA to the emg2pose HDF5 root}"
: "${META:?Set META to the metadata CSV used for the existing runs}"

PYTHON=${PYTHON:-python}
OUT=${OUT:-outputs/queue}
LR=${LR:-0.0003}
EPOCHS=${EPOCHS:-100}
BATCH_SIZE=${BATCH_SIZE:-512}
ACCUM=${ACCUM:-2}
DEVICES=${DEVICES:-1}
SEED=${SEED:-42}
LANE=${LANE:-all}
ANALYSIS_SPLIT=${ANALYSIS_SPLIT:-val}
DEVICE_ANALYSIS=${DEVICE_ANALYSIS:-cuda}
DEVICE_EVAL=${DEVICE_EVAL:-cuda}
CKPT_B=${CKPT_B:-outputs/round1/b_gru1/checkpoints/best.ckpt}
CKPT_BC=${CKPT_BC:-outputs/round1/bc_gru1_lr3e-4/checkpoints/best.ckpt}

mkdir -p "$OUT/.done" "$OUT/logs"

run_stage() {
  local name=$1; shift
  local marker="$OUT/.done/$name"
  if [ -f "$marker" ]; then
    echo "[queue] skip  $name (done)"
    return 0
  fi
  echo "[queue] start $name  $(date -Is)"
  local started=$SECONDS
  if "$@" > "$OUT/logs/$name.log" 2>&1; then
    touch "$marker"
    echo "[queue] ok    $name  ${SECONDS}s  -> $OUT/logs/$name.log"
  else
    local code=$?
    echo "$code" > "$OUT/.done/$name.failed"
    echo "[queue] FAIL  $name  exit=$code  -> tail of $OUT/logs/$name.log" >&2
    tail -n 20 "$OUT/logs/$name.log" >&2 || true
  fi
  echo "[queue]       $name took $((SECONDS - started))s"
}

need_ckpt() {
  local path=$1
  if [ ! -f "$path" ]; then
    echo "[queue] missing checkpoint: $path" >&2
    return 1
  fi
}

# ---------------------------------------------------------------- lane: analysis
analysis_lane() {
  if ! need_ckpt "$CKPT_B" || ! need_ckpt "$CKPT_BC"; then
    echo "[queue] analysis lane skipped: checkpoints not found" >&2
    return 1
  fi

  # P0.7 - does the drift come from the drives or from the recurrence?
  run_stage p07_hold_drift \
    "$PYTHON" scripts/hold_drift_probe.py \
      --checkpoint "$CKPT_B" --checkpoint "$CKPT_BC" \
      --names B97 BC88 \
      --data-root "$DATA" --metadata "$META" --split "$ANALYSIS_SPLIT" \
      --device "$DEVICE_ANALYSIS" --chunk-steps 256 \
      --output "$OUT/p07_hold_drift.json"

  # P0.2 - is the EMG time correspondence used at all?
  run_stage p02_emg_ablation \
    "$PYTHON" scripts/emg_ablation.py \
      --checkpoint "$CKPT_B" --checkpoint "$CKPT_BC" \
      --names B97 BC88 \
      --data-root "$DATA" --metadata "$META" --split "$ANALYSIS_SPLIT" \
      --device "$DEVICE_ANALYSIS" --chunk-steps 256 \
      --output "$OUT/p02_emg_ablation.json"

  # P0.3 - MAE versus horizon, with the static baseline on the same runs.
  run_stage p03_horizon \
    "$PYTHON" scripts/horizon_curve.py \
      --checkpoint "$CKPT_B" --checkpoint "$CKPT_BC" \
      --names B97 BC88 \
      --data-root "$DATA" --metadata "$META" --split "$ANALYSIS_SPLIT" \
      --device "$DEVICE_ANALYSIS" --chunk-steps 256 \
      --output "$OUT/p03_horizon_${ANALYSIS_SPLIT}.json"
}

# ------------------------------------------------------------------- lane: train
train_arm() {
  local arm=$1 experiment=$2
  run_stage "train_$arm" \
    "$PYTHON" train.py "experiment=$experiment" \
      "data.root=$DATA" "data.metadata_file=$META" \
      "seed=$SEED" "batch_size=$BATCH_SIZE" \
      "trainer.accumulate_grad_batches=$ACCUM" \
      "trainer.devices=$DEVICES" "trainer.max_epochs=$EPOCHS" \
      "optimizer.lr=$LR" "evaluation.after_fit=false" \
      "hydra.run.dir=$OUT/arms/$arm"
}

eval_arm() {
  local arm=$1
  local ckpt="$OUT/arms/$arm/checkpoints/best.ckpt"
  if [ ! -f "$ckpt" ]; then
    echo "[queue] skip eval_$arm: $ckpt missing" >&2
    return 1
  fi
  run_stage "eval_$arm" \
    "$PYTHON" evaluate.py --checkpoint "$ckpt" \
      --data-root "$DATA" --metadata "$META" --split test \
      --device "$DEVICE_EVAL" --chunk-steps 256 \
      --output "$OUT/arms/$arm/test_results.json"
}

summary() {
  echo
  echo "[queue] ---- finished $(date -Is) ----"
  echo "[queue] done stages:"
  ls -1 "$OUT/.done" 2>/dev/null | sed 's/^/[queue]   ok   /'
  if ls "$OUT/.done"/*.failed >/dev/null 2>&1; then
    echo "[queue] FAILED stages:" >&2
    for file in "$OUT/.done"/*.failed; do
      echo "[queue]   $(basename "$file" .failed) exit=$(cat "$file")" >&2
    done
  fi
}

case "$LANE" in
  analysis) analysis_lane ; summary ;;
  train)
    train_arm b_matched transformer_b_gru
    train_arm bc_matched transformer_bc_gru
    eval_arm b_matched
    eval_arm bc_matched
    summary
    ;;
  all)
    # Analysis is CPU-bound, training is GPU-bound: run them at the same time.
    analysis_lane &
    analysis_pid=$!
    train_arm b_matched transformer_b_gru
    train_arm bc_matched transformer_bc_gru
    wait "$analysis_pid" || true
    eval_arm b_matched
    eval_arm bc_matched
    summary
    ;;
  *) echo "LANE must be analysis, train or all" >&2; exit 2 ;;
esac

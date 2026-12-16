#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out="$PWD/outputs/tcn_m"
mkdir -p "$out"
if [[ ${1:-} != --worker ]]; then
    nohup setsid --fork bash "$0" --worker </dev/null >>"$out/queue.log" 2>&1
    exit
fi
exec 9>"$out/train.lock"
flock -n 9 || exit 0
[[ ! -e $out/complete ]] || exit 0
export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHON="${PYTHON:-$PWD/../b-match-tcn-m-assets/venv/bin/python}"
export B_CKPT="${B_CKPT:-$PWD/../b-match-tcn-m-assets/best.ckpt}"
printf '%s\n' "$$" >"$out/queue.pid"
status() {
    printf '%s %s\n' "$(date -Iseconds)" "$*" | tee "$out/status"
}
trainer_pid=
keepalive_pid=
telemetry_pid=
cleanup() {
    rc=$?
    for pid in "$trainer_pid" "$keepalive_pid" "$telemetry_pid"; do
        if [[ -n $pid ]]; then kill "$pid" 2>/dev/null || true; fi
    done
    if (( rc )); then status "failed (exit $rc)"; fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
resume=()
if [[ -s $out/checkpoints/last.ckpt ]]; then
    resume+=("checkpoint=$out/checkpoints/last.ckpt")
fi
stamp=$(date +%Y%m%dT%H%M%S)
log="$out/train-$stamp.log"
ln -sfn "$(basename "$log")" "$out/train.log"
status "starting TCN-M indexing and training"
bash scripts/train_b_match_decoder.sh tcn_m "hydra.run.dir=$out/hydra" "output_dir=$out" \
    batch_size=216 trainer.accumulate_grad_batches=16 model.encoder_chunk_size=1728 \
    num_workers=6 data.index_workers=8 trainer.enable_progress_bar=false cuda_graph_tcn=true \
    "${resume[@]}" 9>&- >"$log" 2>&1 &
trainer_pid=$!
printf '%s\n' "$trainer_pid" >"$out/train.pid"
"$PYTHON" scripts/p0_gpu_keepalive.py "$trainer_pid" "$out/keepalive.lock" --cache-log "$log" \
    9>&- >>"$out/keepalive.log" 2>&1 &
keepalive_pid=$!
nvidia-smi -i 0 --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 5 \
    9>&- >"$out/gpu-$stamp.csv" 2>"$out/gpu-monitor.log" &
telemetry_pid=$!
wait "$trainer_pid"
trainer_pid=
[[ -s $out/checkpoints/best.ckpt && -s $out/checkpoints/last.ckpt ]]
date -Iseconds >"$out/complete"
status "complete"

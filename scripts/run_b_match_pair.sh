#!/usr/bin/env bash
# Run the frozen-encoder comparison on one GPU, detached from the invoking shell.
set -eu -o pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=${B_MATCH_RUN:-"$PWD/outputs/decoder_comparison"}
mkdir -p "$out"
if [[ ${1:-} != --worker ]]; then
    nohup setsid --fork bash scripts/run_b_match_pair.sh --worker </dev/null >>"$out/queue.log" 2>&1
    exit
fi
exec 9>"$out/queue.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$out/queue.pid"
export TZ=Asia/Shanghai PYTHONUNBUFFERED=1
export PYTHON=${PYTHON:-/root/miniconda3/envs/snn_myohand/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
status() {
    printf '%s %s\n' "$(date -Iseconds)" "$*" | tee "$out/status.tmp"
    mv "$out/status.tmp" "$out/status"
}
trainer_pid=
keepalive_pid=
cleanup() {
    rc=$?
    trap - EXIT
    if [[ -n $trainer_pid ]]; then kill "$trainer_pid" 2>/dev/null || true; fi
    if [[ -n $keepalive_pid ]]; then kill "$keepalive_pid" 2>/dev/null || true; fi
    if (( rc )); then status "failed $arm (exit $rc)"; fi
    exit "$rc"
}
arm=setup
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
git rev-parse HEAD > "$out/source_commit"
for arm in gpm gru; do
    dir="$out/$arm"
    mkdir -p "$dir"
    if [[ -e $dir/complete ]]; then continue; fi
    resume=()
    if [[ -s $dir/checkpoints/last.ckpt ]]; then
        resume+=("checkpoint=$dir/checkpoints/last.ckpt")
    fi
    log="$dir/train-$(date +%Y%m%dT%H%M%S).log"
    ln -sfn "$(basename "$log")" "$dir/train.log"
    status "running $arm"
    bash scripts/train_b_match_decoder.sh "$arm" data.cache_drives_on_gpu=true \
        "hydra.run.dir=$dir/hydra" "output_dir=$dir" trainer.enable_progress_bar=false \
        "${resume[@]}" 9>&- >"$log" 2>&1 &
    trainer_pid=$!
    printf '%s\n' "$trainer_pid" > "$dir/train.pid"
    "$PYTHON" scripts/p0_gpu_keepalive.py "$trainer_pid" "$dir/keepalive.lock" --cache-log "$log" \
        9>&- >>"$dir/keepalive.log" 2>&1 &
    keepalive_pid=$!
    wait "$trainer_pid"
    trainer_pid=
    wait "$keepalive_pid" || true
    keepalive_pid=
    test -s "$dir/checkpoints/best.ckpt" && test -s "$dir/checkpoints/last.ckpt" || exit 1
    date -Iseconds > "$dir/complete"
done
status "complete"

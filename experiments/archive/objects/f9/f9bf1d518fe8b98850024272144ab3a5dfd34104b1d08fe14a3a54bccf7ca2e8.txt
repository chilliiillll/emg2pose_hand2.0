#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
output=${P0_OUTPUT:-outputs/p0_b_match}
tracking=${P0_TRACKING:-outputs/b_match_tracking_5s}
python_bin=${P0_PYTHON:-/root/miniconda3/envs/snn_myohand/bin/python}
checkpoint=${P0_CHECKPOINT:-/root/autodl-tmp/r1_b_matched/output/train/checkpoints/best.ckpt}
data_root=${P0_DATA:-/root/nas-public/mzy/emg2pose_data}
export TZ=Asia/Shanghai PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p -- "$output"
if [[ ${1:-} != --worker ]]; then
    nohup setsid --fork bash scripts/run_p0_after_tracking.sh --worker </dev/null >>"$output/queue.log" 2>&1
    exit
fi

exec 9>"$output/queue.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$output/queue.pid"
status() {
    printf '%s %s\n' "$(date -Iseconds)" "$1" | tee "$output/status.tmp"
    mv "$output/status.tmp" "$output/status"
}
cache_pid=
keepalive_pid=
cleanup() {
    rc=$?
    trap - EXIT
    if [[ -n $keepalive_pid ]]; then kill "$keepalive_pid" 2>/dev/null || true; fi
    if [[ -n $cache_pid ]]; then kill "$cache_pid" 2>/dev/null || true; fi
    if (( rc )); then status "failed (exit $rc)"; fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
status "waiting for 5s Tracking"
while [[ ! -s $tracking.json ]]; do
    if [[ ! -s $tracking.pid ]]; then
        printf '%s\n' "Tracking PID file missing: $tracking.pid" >&2
        exit 1
    fi
    tracking_pid=$(cat "$tracking.pid")
    if ! ps -p "$tracking_pid" -o args= | grep -Fq 'evaluate_tracking.py'; then
        if [[ -s $tracking.json ]]; then break; fi
        printf '%s\n' "Tracking exited without publishing its report. See $tracking.log" >&2
        exit 1
    fi
    sleep 15
done
"$python_bin" - "$tracking.json" "$checkpoint" <<'PY'
import json
import sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
if (report["subset"] or report["split"] != "test" or not report["windows"]
        or Path(report["checkpoint"]).resolve() != Path(sys.argv[2]).resolve()):
    raise SystemExit("Tracking report is not a complete test run for the P0 checkpoint")
PY
args=(--checkpoint "$checkpoint" --data-root "$data_root" --output "$output"
      --device cuda:0 --sessions "${P0_SESSIONS:-300}" --read-workers "${P0_READ_WORKERS:-6}")
status "extracting shared B-match drive cache"
"$python_bin" -m scripts.p0 cache "${args[@]}" 9>&- &
cache_pid=$!
"$python_bin" scripts/p0_gpu_keepalive.py "$cache_pid" "$output/keepalive.lock" 9>&- >>"$output/keepalive.log" 2>&1 &
keepalive_pid=$!
wait "$cache_pid"
cache_pid=
wait "$keepalive_pid" || true
keepalive_pid=
stages=(perturb swap p01 p04)
reports=(01_pose_perturbation.json 02_drive_swap.json 03_p01_future_displacement.json 04_p04_pose_complementarity.json)
for index in "${!stages[@]}"; do
    stage=${stages[index]}
    if [[ -s $output/${reports[index]} ]]; then continue; fi
    status "running $stage"
    "$python_bin" -m scripts.p0 "$stage" "${args[@]}" 9>&-
done
status "complete"

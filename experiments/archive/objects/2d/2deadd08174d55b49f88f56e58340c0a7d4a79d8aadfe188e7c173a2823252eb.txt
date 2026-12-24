#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ ${1:-} != worker ]]; then
    logs=$(mktemp -d phase-c.XXXXXXXX)
    nohup bash run_phase_c.sh worker "$logs" >"$logs/main.log" 2>&1 </dev/null &
    echo "$!" >"$logs/pid"
    echo "$logs"
    exit
fi
logs=$2
exec 9>phase-c.lock
flock -n 9 || exit 1
trap 'echo $? >"$logs/exit"' EXIT
run() {
    local label=$1
    shift
    python -u "$@" >"$logs/$label.log" 2>&1 || {
        local code=$?
        echo "$code" >"$logs/$label.exit"
        return "$code"
    }
    echo 0 >"$logs/$label.exit"
}
run g8 g8.py G8 0 &
left=$!
run g9 phase_c.py G9 1 &
right=$!
status=0
wait "$left" || status=1
wait "$right" || status=1
[[ $status == 0 ]] || exit 1
run motion control46.py G5 --motion
run k4 glmd_v2.py 4 0 &
left=$!
run k8 glmd_v2.py 8 1 &
right=$!
run cpu phase_cpu.py || status=1
wait "$left" || status=1
wait "$right" || status=1
exit "$status"

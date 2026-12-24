#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp
exec 9>gru5.lock
flock -w 25 9
echo $$ >gru5.queue.pid
pid=$(cat five.pid)
echo "Waiting for GRU PID $pid"
while grep -aq 'experiment=b_match_frozen_gru_5s' /proc/"$pid"/cmdline 2>/dev/null; do sleep 10; done
python - <<'PY'
import json,pathlib
p=pathlib.Path('run5')
r=json.loads((p/'fit_result.json').read_text())
if r['steps']!=45300 or not (p/'checkpoints/last.ckpt').is_file() or 'Run saved to' not in pathlib.Path('fit5.log').read_text():
 raise SystemExit('GRU completion not confirmed')
PY
echo "GRU test $(date -u)"
bash eval5.sh run5 >run5/tracking_5s.log 2>&1

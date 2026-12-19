#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp
exec 9>gpm5.lock
flock -w 25 9
echo $$ >gpm5.queue.pid
mkdir run_gpm5
echo "Starting GPM $(date -u)"
bash emg2pose_hand/fit_gpm5.sh >gpm5.log 2>&1 &
child=$!
echo "$child" >gpm5.pid
wait "$child"
python -c 'import json,sys; sys.exit(json.load(open("run_gpm5/fit_result.json"))["steps"] != 45300)'
echo "GPM test $(date -u)"
EVAL_GPU=1 bash eval5.sh run_gpm5 >run_gpm5/tracking_5s.log 2>&1
echo "Complete $(date -u)"

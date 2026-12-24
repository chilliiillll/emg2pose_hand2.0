#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp
export PATH=/root/miniconda3/bin:$PATH
case "$1" in
gru) dir=run5; gpu=0; script=fit5; log=fit5.log;;
gpm) dir=run_gpm5; gpu=1; script=fit_gpm5; log=gpm5.log;;
*) exit 2;;
esac
exec 9>"$1"5.lock
flock -n 9
exec >>"$dir/resume.log" 2>&1
trap 'echo "$(date) exit $?"' EXIT
echo "$(date) starting"
if [[ ! -f $dir/fit_result.json ]]; then
 cp -n "$dir/checkpoints/last.ckpt" "$dir/checkpoints/before_disconnect.ckpt"
 bash emg2pose_hand/"$script".sh checkpoint="$PWD/$dir/checkpoints/last.ckpt" >>"$log" 2>&1 &
 pid=$!
 echo "$pid" >"$dir/train.pid"
 if [[ "$1" == gpm ]]; then echo "$pid" >gpm5.pid; fi
 wait "$pid"
fi
python -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["steps"]!=45300)' "$dir/fit_result.json"
echo "$(date) evaluating"
EVAL_GPU="$gpu" bash eval5.sh "$dir" >"$dir/tracking_5s.log" 2>&1

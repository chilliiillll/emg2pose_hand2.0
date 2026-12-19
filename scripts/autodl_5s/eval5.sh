#!/bin/bash
set -euo pipefail
d=/root/nas-public/mzy/emg2pose_data
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=${EVAL_GPU:-0}
exec /root/miniconda3/bin/python -u emg2pose_hand/evaluate_tracking.py --checkpoint "$1/checkpoints/best.ckpt" --data-root "$d" --metadata "$d/metadata.csv" --split test --reference-table5 --batch-size 64 --read-workers 6 --output "$1/tracking_5s.json" "${@:2}"

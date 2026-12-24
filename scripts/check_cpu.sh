#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2
python3 scripts/snapshot.py
python3 -m compileall -q scripts research emg2pose_hand
python3 -m unittest discover -s tests
python3 research/electrode5/screen50/test_history_grid.py
PYTHONPATH=research/disp200 python3 research/disp200/scripts/test_drift.py

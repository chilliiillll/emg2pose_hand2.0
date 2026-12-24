# Paths for this AutoDL instance. SHORT, CACHE and RIDGE are staging locations.
export WORK="${WORK:-/root/autodl-tmp}"
export DATA="${DATA:-/root/nas-public/mzy/emg2pose_data}"
export SHORT="${SHORT:-$WORK/short}"
export CACHE="${CACHE:-$WORK/p0}"
export RIDGE="${RIDGE:-$CACHE/gate.pt}"
export OUT="${OUT:-$WORK/paired_$(date +%Y%m%d_%H%M%S)_$$}"
export PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
export PYTHONPATH="/root/autodl-tmp/paired-deps${PYTHONPATH:+:$PYTHONPATH}"

#!/bin/bash
set -euo pipefail
source scripts/autodl_paths.sh
export PYTHONPATH="$PWD:$PYTHONPATH" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p ../control2 ../drive_ablation
if [[ ! -f ../drive_ablation/gru_states.pt || ! -f ../drive_ablation/gpm_states.pt ]]; then python scripts/drive_states.py; fi
if [[ ! -f ../drive_ablation/gru_mix.npz || ! -f ../drive_ablation/gpm_mix.npz ]]; then python scripts/drive_ablate.py mix; fi
python scripts/u_train_data.py
python scripts/u_control.py
python scripts/u_transfer.py
for s in 42 43 44; do
 python scripts/u_tune.py "$s"
 python scripts/u_validate.py "$s"
done
python scripts/u_results.py
python scripts/u_repeat.py

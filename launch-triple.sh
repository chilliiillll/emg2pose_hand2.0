#!/usr/bin/env bash
ulimit -c 0
set -u
cd "$(dirname "$0")" || exit 1
run_dir=$1
export CUDA_VISIBLE_DEVICES=0,1,2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NCCL_P2P_DISABLE=1 HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
export MASTER_ADDR=127.0.0.1 WORLD_SIZE=3
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
pids=()
for rank in 0 1 2; do
  RANK=$rank LOCAL_RANK=$rank ../emg2pose/bin/python -u train.py experiment=transformer_b_gru data.root=/root/host-share/mzy/emg2pose_data data.metadata_file=metadata.csv trainer.accelerator=gpu trainer.devices=3 +trainer.strategy=ddp trainer.precision=bf16-mixed trainer.enable_progress_bar=false batch_size=256 num_workers=4 "hydra.run.dir=$run_dir" > "$run_dir/rank-$rank.log" 2>&1 &
  pids+=("$!")
done
result=0
while (( ${#pids[@]} )); do
  finished=
  wait -n -p finished "${pids[@]}" || result=$?
  if (( result != 0 )); then
    kill "${pids[@]}" 2>/dev/null || true
    wait
    break
  fi
  remaining=()
  for pid in "${pids[@]}"; do
    if [[ $pid != "$finished" ]]; then remaining+=("$pid"); fi
  done
  pids=("${remaining[@]}")
done
printf '%s\n' "$result" > "$run_dir/train.exit-code"
exit "$result"

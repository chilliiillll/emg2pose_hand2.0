#!/bin/bash
set -euo pipefail
cd /root/autodl-tmp/emg2pose_hand
export PATH=/root/miniconda3/bin:$PATH OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
echo $$ > ../five.pid
d=/root/nas-public/mzy/emg2pose_data
b=/root/autodl-tmp/checkpoints/bestb.ckpt
export CUDA_VISIBLE_DEVICES=0
exec python train.py experiment=b_match_frozen_gru_5s source_checkpoint="$b" data.root="$d" data.metadata_file="$d/metadata.csv" data.window_cache=/root/autodl-tmp/cache5 normalization_file=/root/autodl-tmp/norm.json trainer.max_epochs=-1 +trainer.max_steps=45300 hydra.run.dir=/root/autodl-tmp/run5 +data.fit_only=true trainer.devices=1 batch_size=340 data.cache_drives_on_gpu=true +cached_gru_graph=true "$@"

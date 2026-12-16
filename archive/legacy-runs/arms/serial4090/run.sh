#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/emg2pose_hand2.0-c84354e
export CUDA_VISIBLE_DEVICES=0,1,2 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$PWD/outputs/arms/serial4090
data=/root/host-share/mzy/emg2pose_data
common=(experiment=b_gru1 "data.root=$data" "data.metadata_file=$data/metadata.csv" "normalization_file=$PWD/outputs/arms/bc_gru_aux/normalization.json" "+data.window_cache=$PWD/outputs/round1-window-cache" batch_size=1152 trainer.accumulate_grad_batches=1 model.encoder_chunk_size=3456 optimizer.lr=0.0003 num_workers=6 trainer.devices=3 trainer.precision=bf16-mixed trainer.enable_progress_bar=false evaluation.after_fit=false)
run_train() {
  local arm=$1
  shift
  if [[ -s "$out/$arm/fit_result.json" ]]; then return; fi
  local resume=()
  if [[ -s "$out/$arm/checkpoints/last.ckpt" ]]; then resume=("checkpoint=$out/$arm/checkpoints/last.ckpt"); fi
  USE_LIBUV=0 torchrun --master-addr=127.0.0.1 --master-port=29631 --nproc-per-node=3 train.py "${common[@]}" "$@" "${resume[@]}" "hydra.run.dir=$out/$arm" >> "$out/$arm.log" 2>&1
  test -s "$out/$arm/fit_result.json"
}
run_train b_poseonly +model.zero_emg=true trainer.max_epochs=100
run_train b_electrode_adapter +fit_scope=electrode_adapter +source_checkpoint=/root/autodl-tmp/bestb.ckpt +model.encoder_kwargs.electrode_attention=true trainer.max_epochs=20
CUDA_VISIBLE_DEVICES=2 python -u scripts/emg_ablation.py --checkpoint ../bestb.ckpt --names Bmatch --data-root "$data" --metadata "$data/metadata.csv" --split val --max-sessions 200 --device cuda --chunk-steps 256 --output "$out/p02_bmatch200.json" >> "$out/p02.log" 2>&1

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="$(pwd)/.."
py="${PYTHON:-$root/emg2pose/bin/python}"
data="${DATA_ROOT:-/root/host-share/mzy/emg2pose_data}"
out="${OUTPUT:-$root/experiments/l2_direct}"
cache="${WINDOW_CACHE-$root/experiments/round1-window-cache}"
batch="${MICRO_BATCH:-384}"
(( batch > 0 && 3072 % batch == 0 && 3456 % batch == 0 )) || exit 2
args=(experiment=l2_direct data.root="$data" data.metadata_file="$data/metadata.csv"
      batch_size="$batch" model.encoder_chunk_size="$batch" hydra.run.dir="$out")
if [[ -n "$cache" ]]; then
    stats="${NORMALIZATION:-$root/experiments/emg2pose_hand2.0-c84354e/round1/b_gru1/normalization.json}"
    [[ -f "$stats" && -f "$cache/train/index.json" ]] || exit 3
    args+=(++data.window_cache="$cache" normalization_file="$stats")
fi
last="$out/checkpoints/last.ckpt"
if [[ ! -f "$last" ]]; then
    "$py" train.py "${args[@]}" trainer.max_epochs=2 trainer.accumulate_grad_batches=$((3072 / batch))
fi
epoch=$("$py" -c 'import torch, sys; print(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["epoch"] + 1)' "$last")
if (( epoch < 2 )); then
    "$py" train.py "${args[@]}" checkpoint="$last" trainer.max_epochs=2 trainer.accumulate_grad_batches=$((3072 / batch))
fi
if (( epoch < 100 )); then
    "$py" train.py "${args[@]}" checkpoint="$last" trainer.accumulate_grad_batches=$((3456 / batch))
fi

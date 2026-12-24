#!/usr/bin/env bash
# Run both decoders from the same pretrained B encoder and GRU.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${B_CKPT:?Set B_CKPT to the single-GRU B checkpoint}"
: "${DATA:?Set DATA to the original emg2pose data root}"
: "${META:?Set META to the metadata CSV used to train B}"
electrodes=${ELECTRODES:-off}
case "$electrodes" in
  on) enabled=true ;;
  off) enabled=false ;;
  *) echo "ELECTRODES must be on or off" >&2; exit 2 ;;
esac
out=${OUT:-outputs/fixed-b-electrodes-$electrodes}
python_bin=${PYTHON:-python}
source_ckpt=$B_CKPT
common=(experiment=fixed_b_gru "data.root=$DATA" "data.metadata_file=$META"
        "model.encoder_kwargs.electrode_attention=$enabled"
        "model.encoder_chunk_size=${ENCODER_CHUNK_SIZE:-64}"
        "seed=${SEED:-42}" "batch_size=${BATCH_SIZE:-16}"
        "trainer.devices=${DEVICES:-1}" "trainer.max_epochs=${EPOCHS:-100}"
        evaluation.after_fit=false "$@")

# Write to a fresh directory so best.ckpt always belongs to this comparison.
mkdir -p "$(dirname "$out")"
mkdir "$out"
if [[ $enabled == true ]]; then
  "$python_bin" train.py "${common[@]}" "source_checkpoint=$source_ckpt" \
    fit_scope=electrode_adapter "trainer.max_epochs=${ADAPTER_EPOCHS:-${EPOCHS:-100}}" \
    "hydra.run.dir=$out/adapter"
  source_ckpt="$out/adapter/checkpoints/best.ckpt"
fi

for arm in gru gru_qkv; do
  joint_qkv=false
  if [[ $arm == gru_qkv ]]; then joint_qkv=true; fi
  "$python_bin" train.py "${common[@]}" "source_checkpoint=$source_ckpt" \
    "model.decoder_kwargs.joint_qkv=$joint_qkv" "hydra.run.dir=$out/$arm"
done

for arm in gru gru_qkv; do
  "$python_bin" evaluate.py --checkpoint "$out/$arm/checkpoints/best.ckpt" \
    --data-root "$DATA" --metadata "$META" --split val --device "${EVAL_DEVICE:-cuda}" \
    --output "$out/$arm/val.json"
done
"$python_bin" compare_runs.py "$out/gru/val.json" "$out/gru_qkv/val.json"

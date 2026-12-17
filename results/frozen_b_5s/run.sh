#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ -d "$here/source" ]]; then cd "$here/source"; else cd "$here/../.."; fi
: "${WORK:?absolute run directory}" "${DATA:?absolute HDF5 directory}"
export OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
b="$WORK/checkpoints/bestb.ckpt"
case "$1" in
 prepare)
 python - "$b" "$WORK/norm.json" <<'PY'
import json,sys,torch
c=torch.load(sys.argv[1],map_location="cpu",weights_only=False)
assert c["epoch"]==93
with open(sys.argv[2],"w") as f: json.dump(c["normalization"],f)
PY
 exec python prepare_window_cache.py --five --fit-only --workers 16 --data-root "$DATA" --metadata "$DATA/metadata.csv" --normalization "$WORK/norm.json" --output "$WORK/cache5" --reserve-gib 12;;
 gru) exp=b_match_frozen_gru_5s; out="$WORK/run5";;
 gpm) exp=b_match_gpm_5s; out="$WORK/run_gpm5";;
 *) exit 2;;
esac
extra=()
if [[ -f "$out/checkpoints/last.ckpt" ]]; then extra+=("checkpoint=$out/checkpoints/last.ckpt"); fi
if [[ ! -f "$out/fit_result.json" ]]; then
 python train.py experiment="$exp" source_checkpoint="$b" data.root="$DATA" data.metadata_file="$DATA/metadata.csv" \
 data.window_cache="$WORK/cache5" normalization_file="$WORK/norm.json" trainer.max_epochs=-1 +trainer.max_steps=45300 \
 hydra.run.dir="$out" +data.fit_only=true trainer.devices=1 batch_size=340 data.cache_drives_on_gpu=true "+cached_${1}_graph=true" "${extra[@]}"
fi
python evaluate_tracking.py --checkpoint "$out/checkpoints/best.ckpt" --data-root "$DATA" --metadata "$DATA/metadata.csv" \
 --split test --reference-table5 --batch-size 64 --read-workers 6 --output "$out/tracking_5s.json"

#!/usr/bin/env bash
# Train one fresh decoder on the fixed B-match encoder.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
case "${1:-}" in
  gpm) experiment=b_match_gpm ;;
  gru) experiment=b_match_frozen_gru ;;
  tcn_m) experiment=b_match_tcn_m ;;
  *) echo "Usage: $0 {gpm|gru|tcn_m} [Hydra overrides ...]" >&2; exit 2 ;;
esac
shift
checkpoint=${B_CKPT:-/root/autodl-tmp/r1_b_matched/output/train/checkpoints/best.ckpt}
data=${DATA:-/root/nas-public/mzy/emg2pose_data}
cache=${WINDOW_CACHE-/tmp/emg2pose-r1-window-cache}
cache_args=()
if [[ $experiment != b_match_tcn_m && -n $cache && -d $cache ]]; then
    cache_args+=("data.window_cache=$cache")
fi
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
exec "${PYTHON:-python}" train.py "experiment=$experiment" "source_checkpoint=$checkpoint" \
    "data.root=$data" "data.metadata_file=${META:-$data/metadata.csv}" \
    "hydra.run.dir=outputs/$experiment/\${now:%Y-%m-%d_%H-%M-%S}" "${cache_args[@]}" "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
exec 8>outputs/after.lock
flock -n 8 || exit 0
echo $$ > outputs/after.pid
status() { date -Iseconds | tr '\n' ' ' > outputs/after.status; echo "$*" | tee -a outputs/after.status; }
trap 'status "failed line $LINENO"' ERR
run=../b-match-tcn-m/outputs/tcn_m
assets=../b-match-tcn-m-assets
py=$assets/venv/bin/python
source_ckpt=$assets/best.ckpt
weights=../tcn-weights
data=/root/nas-public/mzy/emg2pose_data
result=results/tcn_m_20261218
cache=outputs/p0
p0=results/r1_b_matched/p0_2026-12-15/source
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH=$PWD:$PWD/$p0
publish() {
    git add -f -- "$result"
    if ! git diff --cached --quiet -- "$result"; then
        git -c user.name=Codex -c user.email=codex@localhost commit -m "$1" --only -- "$result"
    fi
    for delay in 0 10 30; do
        sleep "$delay"
        if timeout 180 git -c credential.helper='!gh auth git-credential' push github HEAD:refs/heads/results/tcn-m-20261218; then
            return
        fi
    done
    echo "Push pending" > outputs/push-pending
}
status waiting
while [[ ! -s $run/complete ]]; do
    if grep -q failed "$run/status"; then status training-failed; exit 1; fi
    sleep 30
done
status archive
mkdir -p "$result/training"
cp "$run"/{config.json,data_summary.json,normalization.json,complete,checkpoints/best.ckpt,checkpoints/last.ckpt,hydra/.hydra/config.yaml,hydra/.hydra/overrides.yaml,train.log} "$result/training/"
cp "$run"/metrics/version_0/metrics.csv "$result/training/"
(cd "$result/training" && sha256sum *.ckpt > SHA256SUMS)
publish 'Archive completed TCN-M training, configuration, metrics and weights'
(cd "$weights" && head -2 SHA256SUMS.frozen5 | sha256sum -c -)
tcn=$result/training/best.ckpt
status cache
"$py" scripts/tcn_cache.py "$source_ckpt" "$data" "$cache" cuda:0 300
status ridge
if [[ ! -s $result/ridge/results.json ]]; then
    "$py" -c 'from scripts import p04b as p; from pathlib import Path; import sys; p.CACHE,p.CKPT,p.OUT=map(Path,sys.argv[1:]); p.main()' "$cache" "$source_ckpt" "$result/ridge"
fi
ridge=$result/ridge/gate.pt
publish 'Rebuild P0.4b Ridge and Gate control on original folds'
device=$("$py" -c 'import torch; print("cuda:0" if torch.cuda.is_available() else "cpu")')
status "fusion + independent ($device)"
test_pid=
if [[ ! -s $result/test.json ]]; then
    "$py" scripts/tcn_test.py "$source_ckpt" "$tcn" "$data" outputs/test.tmp "$device" 0 "$ridge" &
    test_pid=$!
fi
if [[ ! -s $result/fusion/results.json ]]; then
    stage=outputs/fusion-$(date +%s)
    "$py" scripts/evaluate_fusion.py --cache "$cache" --source "$source_ckpt" --tcn "$tcn" \
        --gru "$weights/run5/checkpoints/best.ckpt" --gpm "$weights/run_gpm5/checkpoints/best.ckpt" \
        --ridge "$ridge" --device cpu --batch 32 --epochs 20 --output "$stage"
    mv "$stage" "$result/fusion"
fi
publish 'Report closed-loop A-H, paired Ridge, complementarity and refitted gates'
if [[ -n $test_pid ]]; then
    status "waiting for independent ($device)"
    wait "$test_pid"
    mv outputs/test.tmp "$result/test.json"
fi
publish 'Report official independent test results on common TCN and Ridge frames'
git -c credential.helper='!gh auth git-credential' push github HEAD:refs/heads/results/tcn-m-20261218
status complete

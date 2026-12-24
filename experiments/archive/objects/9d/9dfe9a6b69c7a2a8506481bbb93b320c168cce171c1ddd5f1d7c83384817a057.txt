"""P0.5. Score a frozen initial pose on the training loader's cached validation grid."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from emg2pose_hand.data import load_splits
from emg2pose_hand.window_cache import CachedWindows

RUNS = PROJECT / "outputs/round1"
OUT = PROJECT / "outputs/plan_v2/phase0_long"


def main():
    config = json.loads((RUNS / "b_gru1/config.json").read_text())
    data = config["data"]
    records = load_splits(data["root"], data["metadata_file"])["val"]
    stats = json.loads(Path(config["normalization_file"]).read_text())
    cache = CachedWindows(data["window_cache"], "val", records, stats, data)
    steps = data["rollout_steps"]
    assert len(records) == 1950 and len(cache) == 161306 and steps == 50
    angles_per_window = (steps - 1) * 20
    totals = np.zeros(len(records), dtype=np.float64)
    counts = np.zeros(len(records), dtype=np.int64)
    rank_numerator = np.zeros(3, dtype=np.float64)
    rank_count = np.zeros(3, dtype=np.int64)
    n = 0
    first_error = None
    for path in cache.shards:
        source = np.memmap(path, mode="r", dtype=cache.dtype)
        for i in range(0, len(source), 128):
            batch = source[i:i+128]
            truth = np.ascontiguousarray(batch["angles"])
            per_window = np.rad2deg(np.abs(truth[:, 1:] - truth[:, :1])).sum(axis=(1, 2), dtype=np.float64)
            assert np.isfinite(per_window).all()
            np.add.at(totals, batch["session"], per_window)
            np.add.at(counts, batch["session"], 1)
            ranks = np.arange(n, n + len(batch)) % 3
            np.add.at(rank_numerator, ranks, per_window)
            np.add.at(rank_count, ranks, 1)
            if n == 0:
                first_error = per_window[0]
            n += len(batch)
        del source
    # DistributedSampler(shuffle=False, drop_last=False) pads from the beginning.
    assert n == len(cache) and n % 3 == 2
    rank_count[2] += 1
    rank_numerator[2] += first_error
    groups = {}
    for name in sorted({r.generalization for r in records}):
        mask = np.array([r.generalization == name for r in records])
        groups[name] = dict(sessions=int(mask.sum()), windows=int(counts[mask].sum()),
                            q0_mae_deg=float(totals[mask].sum() / (counts[mask].sum()*angles_per_window)))
    report = dict(
        split="val", metadata_recordings=len(records), scored_recordings=int((counts > 0).sum()),
        windows=n, scored_frames_per_window=steps-1, output_interval_seconds=0.01,
        initial_pose_scored=False, windows_equal_weight=True,
        scored_frame_joint_elements=int(n*angles_per_window),
        q0_mae_deg=float(totals.sum() / (n * angles_per_window)),
        ddp_three_rank_windows=rank_count.tolist(),
        ddp_three_rank_local_q0_mae_deg=(rank_numerator/(rank_count*angles_per_window)).tolist(),
        ddp_note="Three-rank sequential validation sampler padding is reported separately. The historical training logger did not request sync_dist; rank-local values and unique-window pooled values are distinguished.",
        groups=groups,
        protocol="Official val split, original cached 400-sample causal history, stride 20, 50 angles, start stride 1000. Hold each window's observed q0, exclude first angle, aggregate remaining 49 x 20 absolute errors.",
        comparison_note="Short-window validation q0 must be compared to short-window validation MAE. A five-second test result changes both split and horizon.",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"validation_static_per_session.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "generalization", "windows", "q0_mae_deg"])
        for i,r in enumerate(records):
            writer.writerow([r.filename, r.generalization, counts[i],
                             totals[i]/(counts[i]*angles_per_window) if counts[i] else ""])
    dest = OUT/"validation_static.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(dest)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

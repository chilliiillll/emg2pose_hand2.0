"""Score the P1 fast-extension windows and post-motion holds."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from emg2pose_hand.constants import JOINT_NAMES

MODELS = ("b_match", "gru", "gpm")
FLEX = np.array([i for i, name in enumerate(JOINT_NAMES) if name.endswith("_FE")])
WIDTH = 20
DT = 0.01


def score(directory, models=MODELS):
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))

    def add(model, metric, values):
        count = totals[model][metric]
        count[0] += values.size
        count[1] += float(values.sum(dtype=np.float64))

    files = sorted(directory.glob("*.npz"))
    if not files:
        raise ValueError(f"No predictions in {directory}")
    for path in files:
        with np.load(path) as saved:
            limits = np.cumsum(np.r_[0, saved["lengths"]]).astype(int)
            if len(limits) == 1:
                continue
            keys = ("truth", *models)
            traces = {key: np.rad2deg(saved[key])[:, FLEX] for key in keys}
            for left, right in zip(limits, limits[1:]):
                truth = traces["truth"][left:right]
                starts = np.arange(0, len(truth) - WIDTH, WIDTH)
                ends = starts + WIDTH
                events, joints = np.where(truth[starts] - truth[ends] >= 20)
                start, end = starts[events], ends[events]
                frames = start[:, None] + np.arange(WIDTH + 1)
                gold = truth[frames, joints[:, None]]
                amplitude = gold[:, 0] - gold[:, -1]
                gold_speed = np.abs(np.diff(gold, axis=1)) / DT
                for model in models:
                    pred = traces[model][left:right]
                    motion = pred[frames, joints[:, None]]
                    speed = np.abs(np.diff(motion, axis=1)) / DT
                    recovery = (motion[:, 0] - motion[:, -1]) / amplitude
                    add(model, "true_mean_speed_deg_s", gold_speed.mean(axis=1))
                    add(model, "predicted_mean_speed_deg_s", speed.mean(axis=1))
                    add(model, "peak_speed_ratio", speed.max(axis=1) / gold_speed.max(axis=1))
                    add(model, "amplitude_recovery", recovery)
                    for low, high in ((20, 30), (30, 45), (45, 60), (60, np.inf)):
                        add(model, f"amplitude_recovery_{low}_{high:g}_deg",
                            recovery[(amplitude >= low) & (amplitude < high)])
                    for index, joint in enumerate(FLEX):
                        add(model, f"amplitude_recovery_{JOINT_NAMES[joint]}", recovery[joints == index])
                    for delay in (10, 20):
                        valid = end + delay < len(truth)
                        hold = truth[end[valid, None] + np.arange(delay + 1), joints[valid, None]]
                        stable = np.ptp(hold, axis=1) <= 3
                        selected = np.flatnonzero(valid)[stable]
                        add(model, f"end_recovery_on_{delay * 10}_ms_hold_subset", recovery[selected])
                        later = pred[end[selected] + delay, joints[selected]]
                        add(model, f"amplitude_recovery_plus_{delay * 10}_ms",
                            (motion[selected, 0] - later) / amplitude[selected])
    return {
        "prediction_files": len(files),
        "metrics": {model: {metric: {"events": n, "mean": total / n if n else None}
                            for metric, (n, total) in values.items()}
                    for model, values in totals.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(score(args.predictions), indent=2, allow_nan=False) + "\n")

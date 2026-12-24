"""Run the archived P0 analyses and motion diagnostics on a B-GRU checkpoint."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P0 = ROOT / "results/r1_b_matched/p0_2026-12-15"
sys.path[:0] = [str(ROOT), str(P0 / "source")]
from emg2pose_hand.constants import JOINT_NAMES
from scripts.p0_common import (
    FAST, FLEXION, HOLD, HORIZON, build_cache, grouped, motion, recordings, write_json,
)
from scripts.p0_interventions import swap
from scripts.p0_probes import LAGS, motion_probe
from scripts.layer_probe import digest
from scripts.frontend_tracking import tracking


def diagnostics(q, pred):
    """Return per-window samples. q and pred are aligned continuous runs in radians."""
    t = np.arange(LAGS, len(q) - HORIZON)
    if not len(t):
        return {}
    strata, delta = motion(q, t)
    estimate = np.rad2deg(pred[t + HORIZON] - pred[t])
    error = np.abs(estimate - delta)
    pose_error = np.abs(np.rad2deg(pred[t + HORIZON] - q[t + HORIZON]))
    hold = strata == "hold"
    fast = strata == "fast"
    results = {
        "pose_mae_deg": pose_error.mean(1),
        "hold_pose_mae_deg": pose_error[hold].mean(1),
        "hold_drift_100ms_deg": np.abs(estimate[hold]).mean(1),
    }
    ext = FLEXION[delta[:, FLEXION].argmin(1)]
    ix = np.arange(len(t))
    mask = delta[ix, ext] <= -FAST
    results["extension_amplitude_mae_deg"] = error[ix, ext][mask]
    results["extension_amplitude_bias_deg"] = (delta - estimate)[ix, ext][mask]

    target = FLEXION[np.abs(delta[:, FLEXION]).argmax(1)]
    guessed = FLEXION[np.abs(estimate[:, FLEXION]).argmax(1)]
    hit = (target // 4 == guessed // 4) & (np.abs(estimate[ix, guessed]) > HOLD)
    results["finger_accuracy"] = hit[fast]
    other = (pose_error.sum(1) - pose_error[ix, target]) / (pose_error.shape[1] - 1)
    results["other_joint_mae_deg"] = other[fast]
    for i in range(5):
        name = JOINT_NAMES[4*i].split("_")[0].lower()
        results[f"{name}_accuracy"] = hit[fast & (target // 4 == i)]

    # One event per transition from a quiet 100 ms to a fast 100 ms.
    past = np.rad2deg(q[t] - q[t-HORIZON])
    starts = np.flatnonzero(fast & (np.abs(past[:, FLEXION]).max(1) <= HOLD))
    starts = starts[np.diff(starts, prepend=-2) > 1]
    frames = t[starts]
    joints = target[starts]
    direction = np.sign(delta[starts, joints])

    def crossing(x):
        seq = x[frames[:, None] + np.arange(1, HORIZON+1), joints[:, None]]
        crossed = np.rad2deg(seq - x[frames, joints, None]) * direction[:, None] > HOLD
        return np.where(crossed.any(1), crossed.argmax(1) + 1, 0)

    actual, observed = crossing(q), crossing(pred)
    detected = observed > 0
    results["onset_miss_rate"] = ~detected
    results["onset_delay_ms"] = 10 * (observed - actual)[detected]
    results["onset_mae_ms"] = np.abs(results["onset_delay_ms"])
    return results


def report(args):
    rows = []
    for entry, runs in recordings(args, {"score"}):
        totals = {}
        for _, truth, prediction in runs:
            for name, values in diagnostics(truth, prediction).items():
                if len(values):
                    total, n = totals.get(name, (0.0, 0))
                    totals[name] = total + values.sum(dtype=np.float64), n + len(values)
        for name, (total, n) in totals.items():
            rows.append(dict(file=entry["filename"], metric=name, n=n, value=total/n))
    return dict(rows=rows, summaries=grouped(rows, ("metric",), ("value",)))


def evaluate(args):
    signature = digest(args.checkpoint)
    summary = args.output / "summary.json"
    if (args.output / "p03.json").exists() and summary.exists() and json.loads(summary.read_text())["sha256"] == signature:
        return
    manifest = json.loads((P0 / "recordings.json").read_text())
    args.sessions = len(manifest["entries"])
    args.encoder_chunk = 1024
    args.read_workers = 2
    if digest(args.data_root / "metadata.csv") != manifest["metadata_sha256"]:
        raise ValueError("P0 validation metadata mismatch")
    build_cache(args)
    cached = json.loads((args.output / "drives/manifest.json").read_text())
    if cached["entries"] != manifest["entries"]:
        raise ValueError("Different P0 recording folds")
    results = dict(sha256=signature)
    for name, compute in (("p01", motion_probe), ("motion", report), ("p03", tracking), ("swap", swap)):
        print("Evaluating", name, flush=True)
        data = compute(args)
        if name == "p01" and data["scored_frames"] != 641536:
            raise ValueError("Unexpected P0.1 frame count")
        write_json(args.output / f"{name}.json", data)
        results[name] = data["summaries"]
    write_json(summary, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    evaluate(parser.parse_args())

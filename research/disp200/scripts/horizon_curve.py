"""P0.3 - MAE versus time since the anchor pose, with the static baseline.

Replaces the "long-run vs 5 s" two-point argument with a curve. For every
continuous valid run the decoder gets one true pose at the anchor and then
rolls; the static baseline keeps that same pose for ever. Where the two curves
cross is the model's useful horizon, and the slope before the crossing is the
drift rate in deg/s.

Output is per-checkpoint JSON plus a printed table, so the number can be quoted
directly against the 14.49 deg whole-hand static baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _rollout import load_model  # noqa: E402

from emg2pose_hand.data import load_splits  # noqa: E402
from emg2pose_hand.evaluation import predict_session  # noqa: E402

BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 60.0)
RAD2DEG = 180.0 / np.pi
FE_JOINTS = [i for i, n in enumerate(__import__('emg2pose_hand.constants', fromlist=['JOINT_NAMES']).JOINT_NAMES) if n.endswith('_FE')]   # the dataset stores joint angles in radians


def static_drift(rollout, seconds):
    fe = rollout["target"][:, FE_JOINTS]
    still = np.abs(np.diff(fe, axis=0)).max(axis=1) * RAD2DEG < 0.2
    dt = np.diff(rollout["timestamps"])
    valid = still & (seconds[1:] <= 5) & (np.diff(rollout["run_id"]) == 0) & (dt > 0)
    if valid.any():
        delta = np.diff(rollout["angles"], axis=0)[valid]
        return float(np.abs(delta / dt[valid, None]).mean() * RAD2DEG)
    return None


def per_run_seconds(rollout: dict) -> np.ndarray:
    """Seconds since each run's anchor, computed independently per run_id."""
    seconds = np.full(len(rollout["timestamps"]), np.nan)
    for run_id in np.unique(rollout["run_id"]):
        mask = rollout["run_id"] == run_id
        origin = rollout["timestamps"][mask][0]
        seconds[mask] = rollout["timestamps"][mask] - origin
    return seconds


def static_baseline(rollout: dict) -> np.ndarray:
    """q0 held for the whole run: the anchor's true pose, repeated."""
    baseline = np.empty_like(rollout["target"])
    for run_id in np.unique(rollout["run_id"]):
        mask = rollout["run_id"] == run_id
        baseline[mask] = rollout["target"][mask][0]
    return baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, type=Path)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--chunk-steps", type=int, default=256)
    parser.add_argument("--buckets", nargs="*", type=float, default=list(BUCKETS))
    args = parser.parse_args()

    if args.names and len(args.names) != len(args.checkpoint):
        parser.error("--names must match --checkpoint one for one")
    names = ["static_q0"] + (args.names or [f"model{i}" for i in range(len(args.checkpoint))])

    metadata = args.metadata or args.data_root / "metadata.csv"
    records = load_splits(args.data_root, metadata)[args.split]
    if args.max_sessions:
        records = records[: args.max_sessions]
    print(f"[horizon] {len(records)} sessions from split={args.split}", flush=True)

    edges = [0.0] + sorted(args.buckets)
    totals = {name: {edge: [] for edge in edges} for name in names}
    drift = {name: [] for name in names}

    for index, record in enumerate(records, 1):
        reference = None
        for name, checkpoint in zip(names[1:], args.checkpoint):
            model, stats = load_model(checkpoint, args.device)
            rollout = predict_session(model, record.path, stats, device=args.device,
                                      chunk_steps=args.chunk_steps)
            if rollout is None:
                continue
            if reference is None:
                reference = rollout
                seconds = per_run_seconds(rollout)
                static = static_baseline(rollout)
                static_error = np.abs(static - rollout["target"]).mean(axis=1) * RAD2DEG
                for low, high in zip(edges[:-1], edges[1:]):
                    mask = (seconds >= low) & (seconds < high)
                    if mask.any():
                        totals["static_q0"][low].append(float(static_error[mask].mean()))
            error = np.abs(rollout["angles"] - rollout["target"]).mean(axis=1) * RAD2DEG
            seconds = per_run_seconds(rollout)
            for low, high in zip(edges[:-1], edges[1:]):
                mask = (seconds >= low) & (seconds < high)
                if mask.any():
                    totals[name][low].append(float(error[mask].mean()))
            # drift: mean absolute predicted change per second, first 5 s
            # drift only on ground-truth-static frames, else this measures motion
            rate = static_drift(rollout, seconds)
            if rate is not None:
                drift[name].append(rate)
        if index % 25 == 0:
            print(f"[horizon] {index}/{len(records)} sessions", flush=True)

    table = {}
    for name in names:
        table[name] = {f"{low:g}-{high:g}": (float(np.mean(vals)) if vals else None)
                       for (low, high), vals in
                       zip(zip(edges[:-1], edges[1:]), [totals[name][e] for e in edges[:-1]])}
        table[name]["drift_deg_per_s_5s"] = float(np.mean(drift[name])) if drift[name] else None
        table[name]["sessions_scored"] = len(drift[name])

    header = ["window_s"] + names
    print("\t".join(header))
    for key in table[names[0]]:
        row = [key] + [("  n/a " if table[n][key] is None else f"{table[n][key]:7.2f}")
                       for n in names]
        print("\t".join(row))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"split": args.split, "table": table},
                                      indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"[horizon] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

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

    if len(set(names)) != len(names) or not args.buckets or not np.all(np.diff(edges) > 0):
        parser.error("Use unique names and distinct positive bucket edges")
    models = [load_model(path, args.device) for path in args.checkpoint]
    scored = dict.fromkeys(names, 0)
    for index, record in enumerate(records, 1):
        reference = None
        for name, (model, stats) in zip(names[1:], models):
            rollout = predict_session(model, record.path, stats, device=args.device,
                                      chunk_steps=args.chunk_steps)
            if rollout is None:
                continue
            seconds = per_run_seconds(rollout)
            valid = ~rollout["initialized"] & (seconds < edges[-1])
            scored[name] += int(valid.any())
            if reference is None:
                scored["static_q0"] += int(valid.any())
                reference = rollout
                seconds = per_run_seconds(rollout)
                static = static_baseline(rollout)
                static_error = np.rad2deg(np.abs(static - rollout["target"]).mean(axis=1))
                for low, high in zip(edges[:-1], edges[1:]):
                    mask = valid & (seconds >= low) & (seconds < high)
                    if mask.any():
                        totals["static_q0"][low].append(float(static_error[mask].mean()))
            error = np.rad2deg(np.abs(rollout["angles"] - rollout["target"]).mean(axis=1))
            for low, high in zip(edges[:-1], edges[1:]):
                mask = valid & (seconds >= low) & (seconds < high)
                if mask.any():
                    totals[name][low].append(float(error[mask].mean()))
            # drift: mean absolute predicted change per second, first 5 s
            dt = np.diff(rollout["timestamps"])
            early = (seconds[1:] <= 5) & (np.diff(rollout["run_id"]) == 0) & (dt > 0)
            if early.any():
                delta = np.rad2deg(np.diff(rollout["angles"], axis=0)[early])
                drift[name].append(float(np.abs(delta / dt[early, None]).mean()))
        if index % 25 == 0:
            print(f"[horizon] {index}/{len(records)} sessions", flush=True)

    table = {}
    for name in names:
        table[name] = {f"{low:g}-{high:g}": (float(np.mean(vals)) if vals else None)
                       for (low, high), vals in
                       zip(zip(edges[:-1], edges[1:]), [totals[name][e] for e in edges[:-1]])}
        table[name]["drift_deg_per_s_5s"] = float(np.mean(drift[name])) if drift[name] else None
        table[name]["sessions_scored"] = scored[name]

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

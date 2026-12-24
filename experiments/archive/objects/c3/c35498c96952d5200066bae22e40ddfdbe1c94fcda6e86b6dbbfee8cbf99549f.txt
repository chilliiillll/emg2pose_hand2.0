"""P0.7 - where does the hold-segment drift come from?

Frozen weights, only the drives entering the GRU are changed, and only on
anchors whose *ground truth* is nearly static. Three interventions separate
the candidate causes:

    hold_zero   drives forced to 0 on static anchors
        -> if hold error drops toward the q0 level, the drives never return to
           zero when the hand is still.
    hold_mean   drives replaced by their session-wide static-anchor mean
        -> if this helps but hold_zero does not, the level is right and the
           jitter is the problem.
    hold_ema    drives low-passed on static anchors (alpha=0.1, causal)
        -> intermediate test of the same hypothesis with a realisable filter.

If none of them help, the drift lives in the GRU recurrence and no drive-side
repair can fix it (plan.md branch A vs branch B).

Also reports per-channel drive statistics for each motion class, which is the
cheapest way to see whether a static segment is distinguishable at all.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _rollout import load_model, run_session, split_records  # noqa: E402

from emg2pose_hand.constants import JOINT_NAMES  # noqa: E402

FE = np.array([i for i, name in enumerate(JOINT_NAMES) if name.endswith("_FE")])
HOLD_RANGE = 3.0      # deg peak-to-peak over the 200 ms window
SLOW_RANGE = 20.0     # deg peak-to-peak; anything between the two is "slow"


def motion_class(target: np.ndarray, window: int = 20) -> np.ndarray:
    """0 = hold, 1 = slow, 2 = fast, per output frame."""
    classes = np.zeros(len(target), dtype=np.int8)
    for index in range(len(target)):
        start = max(index - window + 1, 0)
        segment = target[start:index + 1][:, FE]
        if len(segment) < 2:
            continue
        spread = float(np.ptp(segment, axis=0).max())
        classes[index] = 0 if spread <= HOLD_RANGE else (1 if spread < SLOW_RANGE else 2)
    return classes


def summarise(rollout: dict, classes: np.ndarray) -> dict:
    error = np.abs(rollout["angles"] - rollout["target"])
    row = {"overall_mae": float(error.mean())}
    for flag, label in ((0, "hold"), (1, "slow"), (2, "fast")):
        mask = classes == flag
        row[f"{label}_mae"] = float(error[mask].mean()) if mask.any() else None
        row[f"{label}_frames"] = int(mask.sum())
    return row


def make_hook(kind: str, hold_mask: np.ndarray, hold_mean: np.ndarray):
    """Return a drive hook that rewrites only the ground-truth-static anchors."""
    mean_tensor = torch.as_tensor(hold_mean, dtype=torch.float32)

    def hook(drives: torch.Tensor, anchors: np.ndarray, target: np.ndarray) -> torch.Tensor:
        selected = hold_mask[anchors]
        if not selected.any():
            return drives
        trained = drives.dtype
        if kind == "zero":
            drives[:, selected] = 0.0
        elif kind == "mean":
            drives[:, selected] = mean_tensor.to(trained)
        elif kind == "ema":
            state = drives[:, selected][:, 0].clone()
            smoothed = drives.clone()
            for step in range(drives.shape[1]):
                state = 0.9 * state + 0.1 * drives[:, step]
                if selected[step]:
                    smoothed[:, step] = state
            drives = smoothed
        else:
            raise ValueError(kind)
        return drives

    return hook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, type=Path)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--chunk-steps", type=int, default=256)
    args = parser.parse_args()

    if args.names and len(args.names) != len(args.checkpoint):
        parser.error("--names must match --checkpoint one for one")
    names = args.names or [f"model{i}" for i in range(len(args.checkpoint))]
    metadata = args.metadata or args.data_root / "metadata.csv"
    records = split_records(args.data_root, metadata, args.split, args.max_sessions)
    report = {"split": args.split, "sessions": len(records), "models": {}}
    print(f"[hold-drift] {len(records)} sessions from split={args.split}", flush=True)

    for name, checkpoint in zip(names, args.checkpoint):
        model, stats = load_model(checkpoint, args.device)
        window = model.history_samples // model.output_stride
        rows: dict[str, list[dict]] = {key: [] for key in
                                       ("baseline", "hold_zero", "hold_mean", "hold_ema")}
        drive_rows: dict[str, list[dict]] = {"hold": [], "slow": [], "fast": []}

        for index, record in enumerate(records, 1):
            baseline = run_session(model, stats, record.path, device=args.device,
                                   chunk_steps=args.chunk_steps)
            if baseline is None:
                continue

            span = np.arange(len(baseline["target"]))
            classes = motion_class(baseline["target"], window)
            hold_mask = classes == 0
            rows["baseline"].append(summarise(baseline, classes))

            for flag, label in ((0, "hold"), (1, "slow"), (2, "fast")):
                mask = classes == flag
                if mask.sum() > 1:
                    values = baseline["drives"][mask]
                    drive_rows[label].append({
                        "mean": values.mean(axis=0),
                        "std": values.std(axis=0),
                        "jitter": np.abs(np.diff(values, axis=0)).mean(axis=0),
                    })

            if hold_mask.sum() < 2:
                continue
            hold_mean = baseline["drives"][hold_mask].mean(axis=0)

            for kind, label in (("zero", "hold_zero"), ("mean", "hold_mean"), ("ema", "hold_ema")):
                out = run_session(model, stats, record.path, device=args.device,
                                  chunk_steps=args.chunk_steps,
                                  drive_hook=make_hook(kind, hold_mask, hold_mean))
                if out is not None:
                    rows[label].append(summarise(out, classes))

            if index % 20 == 0:
                print(f"[hold-drift] {name}: {index}/{len(records)} sessions", flush=True)

        def aggregate(group, key):
            values = [row[key] for row in group if row.get(key) is not None]
            return float(np.mean(values)) if values else None

        entry: dict = {}
        for variant, group in rows.items():
            entry[variant] = {key: aggregate(group, key) for key in
                              ("overall_mae", "hold_mae", "slow_mae", "fast_mae")}
            entry[variant]["hold_frames"] = int(sum(r["hold_frames"] for r in group))
        for label, group in drive_rows.items():
            if group:
                entry[f"drive_{label}"] = {
                    "mean": np.mean([r["mean"] for r in group], axis=0).round(4).tolist(),
                    "std": np.mean([r["std"] for r in group], axis=0).round(4).tolist(),
                    "jitter": np.mean([r["jitter"] for r in group], axis=0).round(5).tolist(),
                }
        report["models"][name] = entry
        print(f"[hold-drift] {name} baseline {json.dumps(entry['baseline'], ensure_ascii=False)}",
              flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"[hold-drift] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

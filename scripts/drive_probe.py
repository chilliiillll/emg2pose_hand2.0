"""P0.8 - how much pose information do the 40 drives actually carry?

Frozen checkpoints, no training, no GPU required. Rolls the split, then fits a
closed-form ridge map from the drives (with optional causal lags) to the 20
joint angles and prints the error in degrees next to two references measured on
exactly the same rows:

    constant   the best pose you can name without looking at the input
    gru        the trained decoder's own output

Where the probe lands between them says which half of the pipeline is the
problem:

    probe ~ gru     the GRU adds nothing; the drive interface is the limit
    probe >> gru    the drives are uninformative and the GRU is inventing pose
                    from its own recurrence -- which is exactly the drift

The same probe split by hold / slow / fast shows whether the drives move at all
when the hand does. A pose-tracking interface should be far easier to read
during a hold than during a fast reach.

Sessions are split in half: the first half fits the ridge, the second half
scores it. No row is used for both. The normal equations are accumulated
streaming, so memory stays O(features^2) whatever the session length.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _rollout import load_model, run_session, split_records  # noqa: E402
from hold_drift_probe import RAD2DEG, motion_class  # noqa: E402

SAMPLE_PER_SESSION = 200


def stack_lags(drives: np.ndarray, lags: int) -> np.ndarray:
    """[N, D] -> [N - lags, (lags + 1) * D]; block i is the i-step lagged drive."""
    if lags <= 0:
        return drives
    blocks = [np.roll(drives, step, axis=0) for step in range(lags + 1)]
    # The first `lags` rows contain wrapped values from the end of the session.
    return np.concatenate(blocks, axis=1)[lags:]


def solve_ridge(xtx: np.ndarray, xty: np.ndarray, ridge: float) -> np.ndarray:
    dim = xtx.shape[0]
    scale = float(np.trace(xtx)) / dim
    return np.linalg.solve(xtx + ridge * scale * np.eye(dim), xty)


def mae_deg(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.abs(pred - target).mean(axis=0) * RAD2DEG


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, type=Path)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-sessions", type=int, default=100)
    parser.add_argument("--chunk-steps", type=int, default=256)
    parser.add_argument("--lags", type=int, default=10,
                        help="causal drive lags; 10 = 100 ms of context at 100 Hz")
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.names and len(args.names) != len(args.checkpoint):
        parser.error("--names must match --checkpoint one for one")
    names = args.names or [f"model{i}" for i in range(len(args.checkpoint))]
    metadata = args.metadata or args.data_root / "metadata.csv"
    records = split_records(args.data_root, metadata, args.split, args.max_sessions)
    if len(records) < 4:
        raise SystemExit("need at least four sessions to split fit from score")
    half = len(records) // 2
    print(f"[drive-probe] {len(records)} sessions, fit={half} score={len(records) - half}, "
          f"lags={args.lags}", flush=True)

    report = {
        "split": args.split,
        "sessions": len(records),
        "sessions_fit": half,
        "sessions_score": len(records) - half,
        "lags": args.lags,
        "models": {},
    }

    for name, checkpoint in zip(names, args.checkpoint):
        model, stats = load_model(checkpoint, args.device)
        window = model.history_samples // model.output_stride

        xtx = xty = weights = constant = None
        y_sum = None
        y_count = 0
        solved = False

        probe_abs = np.zeros(20)
        gru_abs = np.zeros(20)
        const_abs = np.zeros(20)
        class_abs = {flag: np.zeros(20) for flag in (0, 1, 2)}
        class_n = {flag: 0 for flag in (0, 1, 2)}
        rows_scored = 0

        drive_sample: list[np.ndarray] = []

        for index, record in enumerate(records):
            rollout = run_session(model, stats, record.path, device=args.device,
                                  chunk_steps=args.chunk_steps)
            if rollout is None:
                continue

            drives = rollout["drives"].astype(np.float32)
            target = rollout["target"].astype(np.float32)
            angles = rollout["angles"].astype(np.float32)
            classes = motion_class(rollout["target"], window)

            stride = max(1, len(drives) // SAMPLE_PER_SESSION)
            drive_sample.append(drives[::stride][:SAMPLE_PER_SESSION])

            if len(drives) <= args.lags + 1:
                continue
            features = stack_lags(drives, args.lags)
            feats = np.concatenate(
                [features, np.ones((len(features), 1), dtype=np.float32)], axis=1)
            feats = feats.astype(np.float64)
            y = target[args.lags:]
            pred_angles = angles[args.lags:]
            rows = classes[args.lags:]

            if index < half:
                if xtx is None:
                    dim = feats.shape[1]
                    xtx = np.zeros((dim, dim))
                    xty = np.zeros((dim, y.shape[1]))
                    y_sum = np.zeros(y.shape[1])
                xtx += feats.T @ feats
                xty += feats.T @ y.astype(np.float64)
                y_sum += y.astype(np.float64).sum(axis=0)
                y_count += len(y)
                continue

            if not solved:
                weights = solve_ridge(xtx, xty, args.ridge)
                constant = y_sum / y_count
                solved = True

            pred = feats @ weights
            probe_abs += mae_deg(pred, y) * len(y)
            gru_abs += mae_deg(pred_angles, y) * len(y)
            const_abs += mae_deg(constant, y) * len(y)
            for flag in (0, 1, 2):
                mask = rows == flag
                if mask.any():
                    class_abs[flag] += mae_deg(pred[mask], y[mask]) * int(mask.sum())
                    class_n[flag] += int(mask.sum())
            rows_scored += len(y)

            if (index + 1) % 20 == 0:
                print(f"[drive-probe] {name}: {index + 1}/{len(records)} sessions", flush=True)

        if not solved or rows_scored == 0:
            raise SystemExit(f"{name}: no sessions survived the phase split")

        sample = np.concatenate(drive_sample, axis=0).astype(np.float64)
        centred = sample - sample.mean(axis=0, keepdims=True)
        spectrum = np.linalg.svd(centred, compute_uv=False) ** 2
        spectrum = spectrum / spectrum.sum()

        entry = {
            "rows_scored": rows_scored,
            "probe_mae_deg": float((probe_abs / rows_scored).mean()),
            "gru_mae_deg": float((gru_abs / rows_scored).mean()),
            "constant_mae_deg": float((const_abs / rows_scored).mean()),
            "probe_mae_by_joint": (probe_abs / rows_scored).round(3).tolist(),
            "gru_mae_by_joint": (gru_abs / rows_scored).round(3).tolist(),
            "probe_mae_by_class": {
                label: (float((class_abs[flag] / class_n[flag]).mean())
                        if class_n[flag] else None)
                for flag, label in ((0, "hold"), (1, "slow"), (2, "fast"))
            },
            "class_rows": {label: class_n[flag]
                           for flag, label in ((0, "hold"), (1, "slow"), (2, "fast"))},
            "drive_mean": sample.mean(axis=0).round(4).tolist(),
            "drive_std": sample.std(axis=0).round(4).tolist(),
            "drive_saturated_high": float((sample > 0.95).mean()),
            "drive_saturated_low": float((sample < 0.05).mean()),
            "drive_pca_top10": float(spectrum[:10].sum()),
            "drive_pca_top_k_90": int(np.searchsorted(np.cumsum(spectrum), 0.90) + 1),
        }
        report["models"][name] = entry
        print(f"[drive-probe] {name} probe={entry['probe_mae_deg']:.2f} "
              f"gru={entry['gru_mae_deg']:.2f} constant={entry['constant_mae_deg']:.2f}",
              flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"[drive-probe] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

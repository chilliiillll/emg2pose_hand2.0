"""Evaluate complete nonoverlapping five-second windows and a paired q0 baseline."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from emg2pose_hand.data import load_splits
from emg2pose_hand.training import HandModule
from emg2pose_hand.window_cache import CachedWindows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")

    metadata = args.data_root / "metadata.csv"
    records = load_splits(args.data_root, metadata)["test"]
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        users = {row["filename"].strip(): row["user"].strip()
                 for row in csv.DictReader(handle) if row["split"].strip() == "test"}
    user_names, user_ids = np.unique([users[record.filename] for record in records], return_inverse=True)
    if "" in user_names:
        raise ValueError("Missing user in official test metadata")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    options = {"history_samples": 400, "output_stride": 20, "rollout_steps": 50, "window_stride": 1000}
    cache = CachedWindows(args.cache, "test", records, checkpoint["normalization"], options)
    model = HandModule.load_from_checkpoint(str(args.checkpoint), map_location="cpu").model.cuda().eval()
    if (model.history_samples, model.output_stride) != (400, 20) or not np.isclose(model.dt, 0.01):
        raise ValueError("Checkpoint does not match the five-second window grid")

    windows_per_user = np.zeros(len(user_names), dtype=np.int64)
    error_sums = np.zeros((2, len(user_names)), dtype=np.float64)
    offsets = np.arange(10)
    total = 0
    for path in cache.shards:
        rows = np.memmap(path, mode="r", dtype=cache.dtype)
        # Consecutive cached rows cover 50 distinct pose samples each. A break
        # in session or start index cannot be bridged by a five-second window.
        cuts = np.flatnonzero((np.diff(rows["session"]) != 0) | (np.diff(rows["start"]) != 1000)) + 1
        edges = np.r_[0, cuts, len(rows)]
        starts = np.concatenate([np.arange(begin, end - 9, 10)
                                 for begin, end in zip(edges[:-1], edges[1:])])
        for offset in range(0, len(starts), args.batch_size):
            windows = starts[offset:offset + args.batch_size]
            indices = windows[:, None] + offsets
            targets = rows["angles"][indices].reshape(len(windows), 500, 20)
            raw = np.empty((len(windows), 16, 10380), dtype=np.float32)
            overlap = 380
            raw[:, :, :overlap] = rows["emg"][windows, :, :overlap]
            for part in offsets:
                begin = overlap + part * 1000
                raw[:, :, begin:begin + 1000] = rows["emg"][windows + part, :, overlap:]
            target_tensor = torch.from_numpy(targets).cuda()
            initial = target_tensor[:, 0]
            predictions = model(torch.from_numpy(raw).cuda(), initial)["angles"]
            truth = target_tensor[:, 1:]
            errors = torch.stack([
                (predictions[:, 1:] - truth).abs().mean(dim=(1, 2)),
                (initial[:, None] - truth).abs().mean(dim=(1, 2)),
            ]).rad2deg().cpu().numpy()
            if not np.isfinite(errors).all():
                raise ValueError(f"Nonfinite window errors in {path}")
            group = user_ids[rows["session"][windows]]
            np.add.at(windows_per_user, group, 1)
            for sums, error in zip(error_sums, errors, strict=True):
                np.add.at(sums, group, error)
            total += len(windows)
        print(f"{path.name}: {total} complete windows", flush=True)

    active = windows_per_user > 0
    if not active.any():
        raise ValueError("No evaluable five-second windows")
    means = error_sums[:, active] / windows_per_user[active]
    results = {
        "checkpoint": str(args.checkpoint.resolve()),
        "split": "test",
        "protocol": "Nonoverlapping 500-pose windows in each contiguous valid run, "
                    "starting at the first pose with full causal EMG history. Initialize from "
                    "GT with zero velocity and hidden state. Exclude the initialization frame, "
                    "and average windows per user before taking the mean across users.",
        "output_sample_rate_hz": 100,
        "windows": total,
        "users": int(active.sum()),
        "scored_frames": total * 499,
        "user_weighted_mae_deg": {"b_match": float(means[0].mean()), "static_q0": float(means[1].mean())},
        "frame_weighted_mae_deg": {"b_match": float(error_sums[0].sum() / total),
                                   "static_q0": float(error_sums[1].sum() / total)},
        "per_user": [
            {"user": user, "windows": int(count), "b_match_mae_deg": float(model_mae),
             "static_q0_mae_deg": float(static_mae)}
            for user, count, model_mae, static_mae in
            zip(user_names[active], windows_per_user[active], *means, strict=True)
        ],
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({key: value for key, value in results.items() if key != "per_user"}, indent=2))


if __name__ == "__main__":
    main()

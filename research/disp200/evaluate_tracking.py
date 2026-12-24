"""Five-second Tracking evaluation for the B-match checkpoint.

Example (each visible GPU processes a disjoint set of recordings):
    python evaluate_tracking.py --checkpoint best.ckpt --data-root DATA \
        --devices cuda:0,cuda:1,cuda:2 --output results/tracking.json

Follows facebookresearch/emg2pose test_analysis.py and pose_modules.py for
window stride. Reports both historical interpolation and anchor-aligned errors.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import statistics
import tempfile
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

SAMPLES = 10_000
HISTORY = 400
STRIDE = 20
LEFT = HISTORY - 1
STEPS = SAMPLES // STRIDE
REFERENCE_CONTEXT = 1790
REFERENCE_WINDOW = REFERENCE_CONTEXT + SAMPLES


def reference_starts(angles):
    """Use the IK mask and inclusive-block boundaries of WindowedEmgDataset."""
    import numpy as np

    valid = np.flatnonzero(~np.isclose(angles, 0).all(axis=1))
    for block in np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1):
        if len(block):
            end = int(block[-1]) - 1
            yield from range(int(block[0]), end - REFERENCE_WINDOW + 1, REFERENCE_WINDOW)


def window_starts(runs):
    """Convert local half-open valid runs to upstream WindowedEmgDataset indices."""
    for start, stop in runs:
        # Upstream get_contiguous_ones returns an inclusive last index, then
        # WindowedEmgDataset.blocks subtracts one before _get_block_len.
        block_end = stop - 2
        yield from range(start, block_end - (LEFT + SAMPLES) + 1, SAMPLES)


def summarize(rows, reference=False):
    """Combine all shards before weighting users equally within each group."""
    totals = defaultdict(lambda: defaultdict(float))
    for row in rows:
        group = totals[row["generalization"], row["user"]]
        group["windows"] += 1
        for name in ("mae_deg", "native_mae_deg", "static_mae_deg"):
            group[name] += row[name]
    users = defaultdict(dict)
    for (condition, user), sums in sorted(totals.items()):
        count = int(sums.pop("windows"))
        users[condition][user] = {
            "windows": count,
            **{key: value / count for key, value in sums.items()},
        }
    result = {}
    for condition, scores in users.items():
        errors = [x["mae_deg"] for x in scores.values()]
        result[condition] = {
            "users": len(scores),
            "windows": sum(x["windows"] for x in scores.values()),
            "mae_deg": statistics.mean(errors),
            "user_sd_deg": (statistics.pstdev(errors) if reference else
                            statistics.stdev(errors) if len(errors) > 1 else None),
            "native_mae_deg": statistics.mean(x["native_mae_deg"] for x in scores.values()),
            "static_mae_deg": statistics.mean(x["static_mae_deg"] for x in scores.values()),
            "per_user": scores,
        }
    return result


def read_windows(item, mean, std, prefetch=False, reference=False):
    import h5py
    import numpy as np

    from emg2pose_hand.data import valid_runs, validate_timeseries

    record, user = item
    # Read from the filesystem outside h5py's process-wide lock so that
    # multiple readers can overlap NAS I/O.
    location = BytesIO(record.path.read_bytes()) if prefetch else record.path
    with h5py.File(location, "r") as source:
        data = validate_timeseries(source)[:]
    result = []
    if reference:
        starts = (start + REFERENCE_CONTEXT for start in reference_starts(data["joint_angles"]))
    else:
        starts = (start + LEFT for start in window_starts(valid_runs(data)))
    emg_length = SAMPLES - STRIDE + 1 if reference else SAMPLES
    for start in starts:
        emg = (data["emg"][start - LEFT:start + emg_length].astype(np.float32) - mean) / std
        target = data["joint_angles"][start:start + SAMPLES].astype(np.float32)
        info = {"filename": record.filename, "user": user,
                "generalization": record.generalization, "target_start": start}
        result.append((info, emg, target))
    return result


def windows(records, stats, read_workers=0, reference=False):
    import numpy as np

    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if not read_workers:
        for item in records:
            yield from read_windows(item, mean, std, reference=reference)
        return

    pending = deque()
    with ThreadPoolExecutor(max_workers=read_workers) as pool:
        for item in records:
            pending.append(pool.submit(read_windows, item, mean, std, prefetch=True, reference=reference))
            if len(pending) > 2 * read_workers:
                yield from pending.popleft().result()
        while pending:
            yield from pending.popleft().result()


def sample_grid(pred, initial, reference):
    import torch

    # Reference has q0..q499. Hold its final pose for the last 19 samples.
    anchors = (torch.cat((pred, pred[:, -1:]), dim=1) if reference
               else torch.cat((initial[:, None], pred), dim=1))
    ticks = torch.arange(SAMPLES, device=pred.device)
    i = ticks // STRIDE
    weight = (ticks % STRIDE).to(pred.dtype)[None, :, None] / STRIDE
    return torch.lerp(anchors[:, i], anchors[:, i + 1], weight)


def score_batch(model, batch, device, reference=False):
    import numpy as np
    import torch
    from torch.nn import functional as F

    info, signals, angles = zip(*batch)
    emg = torch.from_numpy(np.stack(signals)).to(device).transpose(1, 2)
    truth = torch.from_numpy(np.stack(angles)).to(device)
    # CNNHand returns q0 plus one prediction per transition. The last
    # activation is unused by the GRU. Pad only that unused anchor so we
    # can get 500 transitions without reading beyond the scoring window.
    if reference:
        if hasattr(model, "fast_angles"):
            pred = model.fast_angles(model.encode_drives(emg), truth[:, 0])
        else:
            pred = model(emg, truth[:, 0])["angles"]
        native = pred[:, 1:]
    else:
        pred = model(F.pad(emg, (0, 1)), truth[:, 0])["angles"][:, 1:]
        native = pred[:, :-1]
    if pred.shape != (len(batch), STEPS, 20):
        raise ValueError(f"Unexpected prediction shape {pred.shape}")
    aligned = sample_grid(pred, truth[:, 0], reference)
    legacy = F.interpolate(pred.transpose(1, 2), size=SAMPLES, mode="linear",
                            align_corners=False).transpose(1, 2)
    # Native-grid targets t=20..9980 exclude the supplied initial pose.
    errors = torch.stack([
        (aligned - truth).abs().mean(dim=(1, 2)),
        (native - truth[:, STRIDE::STRIDE]).abs().mean(dim=(1, 2)),
        (truth[:, :1] - truth).abs().mean(dim=(1, 2)),
        (legacy - truth).abs().mean(dim=(1, 2)),
    ], dim=1).rad2deg().cpu()
    if not torch.isfinite(errors).all():
        raise ValueError(f"Non-finite scores near {info[0]}")
    return [dict(row, mae_deg=mae, native_mae_deg=native, static_mae_deg=static,
                 legacy_mae_deg=old)
            for row, (mae, native, static, old) in zip(info, errors.tolist())]


def evaluate_shard(checkpoint, records, device, batch_size, read_workers=0, encoder_chunk_size=None, reference=False):
    import torch

    from emg2pose_hand.data import validate_standardizer
    from emg2pose_hand.training import HandModule

    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    module = HandModule.load_from_checkpoint(str(checkpoint), map_location="cpu")
    model = module.model.to(device).eval()
    if encoder_chunk_size is not None:
        model.encoder_chunk_size = encoder_chunk_size
    stats = module.stats
    validate_standardizer(stats)
    if model.decoder_type not in ("gru", "gpm", "direct") or (model.history_samples, model.output_stride, model.dt) != (
        HISTORY, STRIDE, STRIDE / 2000
    ):
        raise ValueError("Expected GRU, GPM or Direct with 400-sample history and 10 ms steps")
    print(f"{device}: {len(records)} recordings, batch size {batch_size}, "
          f"encoder chunk size {model.encoder_chunk_size}, {read_workers} read workers", flush=True)
    rows = []
    batch = []
    next_progress = 1000
    with torch.inference_mode():
        for item in windows(records, stats, read_workers, reference):
            batch.append(item)
            if len(batch) == batch_size:
                rows.extend(score_batch(model, batch, device, reference))
                batch.clear()
                if len(rows) >= next_progress:
                    print(f"{device}: {len(rows)} windows", flush=True)
                    next_progress = (len(rows) // 1000 + 1) * 1000
        if batch:
            rows.extend(score_batch(model, batch, device, reference))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=Path("metadata.csv"))
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--devices", default="cuda:0", help="cpu or comma-separated cuda:N devices")
    parser.add_argument("--batch-size", type=int, default=16, help="Windows per GPU")
    parser.add_argument("--read-workers", type=int, default=0, help="Prefetch threads per device")
    parser.add_argument("--encoder-chunk-size", type=int, help="Encoder windows per forward chunk")
    parser.add_argument("--reference-table5", action="store_true",
                        help="Use the historical vemg2pose Table 5 input windows and scoring")
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--output", type=Path, default=Path("tracking_5s.json"))
    args = parser.parse_args()
    devices = [d.strip() for d in args.devices.split(",")]
    if devices != ["cpu"] and any(not d.startswith("cuda:") or not d[5:].isdigit() for d in devices):
        parser.error("Specify cpu or a list like cuda:0,cuda:1,cuda:2")
    if len(set(devices)) != len(devices):
        parser.error("Specify distinct devices")
    if args.batch_size < 1 or (args.max_sessions is not None and args.max_sessions < 1):
        parser.error("Batch size and session limit must be positive")

    if args.read_workers < 0 or (args.encoder_chunk_size is not None and args.encoder_chunk_size < 1):
        parser.error("Read workers must be nonnegative and encoder chunk size must be positive")

    from emg2pose_hand.data import load_splits

    root = args.data_root.expanduser().resolve()
    metadata = root / args.metadata.expanduser()
    records = load_splits(root, metadata)[args.split][:args.max_sessions]
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        users = {r["filename"].strip(): (r.get("user") or "").strip() for r in csv.DictReader(handle)}
    if not records or any(not users[r.filename] or not r.generalization for r in records):
        raise ValueError("Expected nonempty split with user and generalization for every recording")
    items = [(r, users[r.filename]) for r in records]
    tuning = (args.batch_size, args.read_workers, args.encoder_chunk_size, args.reference_table5)
    if len(devices) == 1:
        rows = evaluate_shard(args.checkpoint, items, devices[0], *tuning)
    else:
        with ProcessPoolExecutor(max_workers=len(devices),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(evaluate_shard, args.checkpoint, items[i::len(devices)],
                                device, *tuning)
                    for i, device in enumerate(devices) if i < len(items)]
            rows = [row for job in jobs for row in job.result()]
    if not rows:
        raise ValueError("No complete IK-valid 5 s windows found")
    rows.sort(key=lambda r: (r["filename"], r["target_start"]))
    summary = summarize(rows, args.reference_table5)
    report = {
        "checkpoint": str(args.checkpoint.resolve()), "split": args.split,
        "metadata": str(metadata), "subset": args.max_sessions is not None,
        "selected_sessions": len(records), "scored_sessions": len({r["filename"] for r in rows}),
        "protocol": "5 s Tracking, per-window q0 and reset, contiguous valid runs, user macro MAE",
        "sample_rate_hz": 2000, "left_context_samples": LEFT, "stride_samples": SAMPLES,
        "predictions_per_window": STEPS, "native_target_count": STEPS - 1,
        "generalization": summary, "windows": rows,
    }
    if args.reference_table5:
        report.update(
            protocol="vemg2pose_table5_window_grid_v1",
            window_samples=REFERENCE_WINDOW,
            stride_samples=REFERENCE_WINDOW,
            left_context_samples=REFERENCE_CONTEXT,
            model_left_context_samples=LEFT,
            scored_samples_per_window=SAMPLES,
            reference_windows=39_806,
            reference_count_matches=len(rows) == 39_806 if args.split == "test" and not report["subset"] else None,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / "report.json"
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, allow_nan=False)
        temporary.replace(args.output)
    for condition, metrics in summary.items():
        print(f"{condition}: {metrics['mae_deg']:.4f} deg, {metrics['users']} users, "
              f"{metrics['windows']} windows")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

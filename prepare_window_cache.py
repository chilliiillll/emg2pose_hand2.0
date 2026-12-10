"""Build reusable full-split training windows with the original sample ordering."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
from pathlib import Path

import h5py
import numpy as np

from emg2pose_hand.data import load_splits, load_standardizer, validate_timeseries, valid_runs, _fingerprint
from emg2pose_hand.window_cache import normalization_id, window_dtype


def build_shard(job):
    destination, first, records, mean, std, options = job
    temporary = destination.with_suffix(".part")
    dtype = window_dtype(options)
    history, stride, steps, shift = (options[k] for k in ("history_samples", "output_stride", "rollout_steps", "window_stride"))
    length = history + (steps - 1) * stride
    targets = history - 1 + np.arange(steps) * stride
    total = 0
    with temporary.open("wb") as output:
        for session, record in enumerate(records, start=first):
            with h5py.File(record.path, "r") as handle:
                rows = validate_timeseries(handle)[:]
            for begin, end in valid_runs(rows):
                starts = np.arange(begin, end - length + 1, shift)
                if not len(starts):
                    continue
                emg = (np.asarray(rows["emg"][begin:end], dtype=np.float32) - mean) / std
                for offset in range(0, len(starts), 128):
                    group = starts[offset:offset + 128]
                    data = np.empty(len(group), dtype=dtype)
                    for j, start in enumerate(group):
                        data["emg"][j] = emg[start-begin:start-begin+length].T
                    indices = group[:, None] + targets
                    data["angles"] = rows["joint_angles"][indices]
                    data["times"] = rows["time"][indices]
                    data["session"] = session
                    data["start"] = group
                    data.tofile(output)
                    total += len(group)
    temporary.replace(destination)
    return destination.name, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "metadata", "normalization", "output"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "build.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    records = load_splits(args.data_root, args.metadata)
    stats = load_standardizer(args.normalization, records["train"])
    options = dict(history_samples=400, output_stride=20, rollout_steps=50, window_stride=1000)
    mean, std = (np.asarray(stats[k], dtype=np.float32) for k in ("mean", "std"))
    with ProcessPoolExecutor(args.workers) as pool:
        for split, sessions in records.items():
            out = root / split
            out.mkdir(exist_ok=True)
            signature = dict(version=1, options=options, normalization=normalization_id(stats),
                             sources=_fingerprint(sessions))
            index = out / "index.json"
            if index.exists():
                old = json.loads(index.read_text())
                if any(old[k] != v for k, v in signature.items()):
                    raise ValueError(f"Use a new directory for different data: {out}")
                continue
            jobs = [(out / f"{i:05d}.bin", i, sessions[i:i+128], mean, std, options)
                    for i in range(0, len(sessions), 128)]
            shards = []
            for result in pool.map(build_shard, jobs):
                shards.append(result)
                if len(shards) % 10 == 0:
                    print(f"{split}: {len(shards)}/{len(jobs)} shards", flush=True)
            if signature["sources"] != _fingerprint(sessions):
                raise ValueError(f"{split} changed during packing")
            temporary = index.with_suffix(".tmp")
            temporary.write_text(json.dumps({**signature, "shards": shards}))
            temporary.replace(index)
            print(f"{split} ready: {sum(count for _, count in shards)} windows", flush=True)


if __name__ == "__main__":
    main()

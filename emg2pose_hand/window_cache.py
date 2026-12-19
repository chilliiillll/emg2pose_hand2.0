"""Read exact precomputed windows from immutable local binary shards."""
from __future__ import annotations

import bisect
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import NUM_CHANNELS, NUM_JOINTS, _fingerprint


def normalization_id(stats):
    keys = ("source_fingerprint", "mean", "std")
    return hashlib.sha256(json.dumps([stats[k] for k in keys]).encode()).hexdigest()


def window_dtype(options):
    history, stride, steps = (options[k] for k in ("history_samples", "output_stride", "rollout_steps"))
    length = history + stride * (steps - 1)
    return np.dtype([("emg", "<f4", (NUM_CHANNELS, length)),
                     ("angles", "<f4", (steps, NUM_JOINTS)), ("times", "<f8", (steps,)),
                     ("session", "<i4"), ("start", "<i8")])


class CachedWindows(Dataset):
    def __init__(self, directory, split, records, stats, options):
        self.directory = Path(directory) / split
        index = json.loads((self.directory / "index.json").read_text())
        if (index["version"] != 1 or index["sources"] != _fingerprint(records)
                or index["normalization"] != normalization_id(stats)
                or any(options[k] != v for k, v in index["options"].items())):
            raise ValueError(f"{split} window cache does not match source data or configuration")
        self.records = records
        self.dtype = window_dtype(options)
        self.shards = []
        self.ends = []
        self.arrays = {}
        total = 0
        for name, count in index["shards"]:
            path = self.directory / name
            if path.stat().st_size != count * self.dtype.itemsize:
                raise ValueError(f"Incomplete window cache shard {path}")
            if count:
                self.shards.append(path)
                total += count
                self.ends.append(total)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect.bisect_right(self.ends, index)
        offset = index - (self.ends[shard - 1] if shard else 0)
        if getattr(self, "pread", False):
            if shard not in self.arrays:
                f = self.shards[shard].open("rb", buffering=0)
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
                self.arrays[shard] = f
            data = bytearray(self.dtype.itemsize)
            if os.preadv(self.arrays[shard].fileno(), [data], offset * len(data)) != len(data):
                raise IOError(f"Short read in {self.shards[shard]}")
            row = np.frombuffer(data, dtype=self.dtype)[0]
        else:
            if shard not in self.arrays:
                self.arrays[shard] = np.memmap(self.shards[shard], mode="c", dtype=self.dtype)
            row = self.arrays[shard][offset]
        angles, times = row["angles"], row["times"]
        record = self.records[int(row["session"])]
        return {"emg": torch.from_numpy(row["emg"]), "joint_angles": torch.from_numpy(angles),
                "timestamps": torch.from_numpy(times), "dt": torch.from_numpy(np.diff(times).astype(np.float32)),
                "q0": torch.from_numpy(angles[0].copy()), "v0": torch.zeros(NUM_JOINTS),
                "session_id": record.path.stem, "generalization": record.generalization,
                "start_index": int(row["start"])}

    def close(self):
        self.arrays.clear()

    def __getstate__(self):
        return {**self.__dict__, "arrays": {}}
